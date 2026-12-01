"""Управляемый запуск и проверка идентичности локальных процессов llama.cpp."""

from contextlib import contextmanager, suppress
from dataclasses import dataclass
import fcntl
from hashlib import file_digest, sha256
from ipaddress import ip_address
import json
import os
from pathlib import Path
import re
from select import select
import signal
import socket
import stat
import subprocess
import sys
from tempfile import NamedTemporaryFile
from threading import Event, Thread
from time import monotonic, sleep
from urllib.parse import urlsplit
from uuid import uuid4

from .config import RagConfig, _private_runtime, load_artifact_lock, loopback_origin
from .inference import profile_from_lock
from .transport import LocalHTTPError, request_json


RUNTIME_FILE = "embedding-runtime.json"
ATTESTATION_FILE = "embedding-attestation.json"
ROLES = ("embedding", "reranker", "describe", "generator")
_MAX_RECORD = 64 * 1024
_GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_LAYER_LOG = re.compile(rb"\boffloaded (\d{1,5})/(\d{1,5}) layers to GPU\b")
_PROJECTOR_LOG = re.compile(rb"\bCLIP using (CUDA0|CPU) backend\b")


class RuntimeErrorCode(RuntimeError):
    """Ошибка запуска или аттестации с кодом без необработанных журналов модели."""

    def __init__(self, code: str, *, role: str | None = None) -> None:
        """Передать фиксированный код и роль, если сбой привязан к процессу."""
        super().__init__(code)
        self.role = role


def _json_bytes(value: dict) -> bytes:
    """Получить компактную каноническую запись для хеша и обмена процессами."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def hash_file(path: Path) -> str:
    """Прочитать SHA-256 файла без загрузки весов целиком в память."""
    try:
        with path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()
    except OSError:
        raise RuntimeErrorCode("runtime_artifact_missing") from None


def _artifact(bundle: Path, item: dict) -> Path:
    """Проверить путь артефакта внутри комплекта и его полную контрольную сумму."""
    try:
        path = (bundle / item["path"]).resolve(strict=True)
        expected = item["sha256"]
    except (TypeError, KeyError, OSError, RuntimeError):
        raise RuntimeErrorCode("runtime_artifact_invalid") from None
    if not path.is_relative_to(bundle) or not path.is_file() or hash_file(path) != expected:
        raise RuntimeErrorCode("runtime_artifact_digest")
    return path


def _binary(bundle: Path, item: dict, commit: str) -> Path:
    """Проверить исполняемый файл b12359 и комплект разделяемых библиотек."""
    binary = _artifact(bundle, item)
    libraries = item.get("libraries")
    if item.get("revision") != commit or not isinstance(libraries, dict) or not libraries:
        raise RuntimeErrorCode("runtime_binary_manifest")
    for name, digest in libraries.items():
        if Path(name).name != name:
            raise RuntimeErrorCode("runtime_library_path")
        relative = binary.parent.relative_to(bundle) / name
        _artifact(bundle, {"path": str(relative), "sha256": digest})
    if not os.access(binary, os.X_OK):
        raise RuntimeErrorCode("runtime_binary_permissions")
    return binary


def _boot_id() -> str:
    """Связать запись со стартом ядра, где действительны PID и start ticks."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        raise RuntimeErrorCode("runtime_boot_identity") from None


def _listen_inode(endpoint: str) -> int:
    """Найти inode единственного слушающего TCP-сокета точного адреса роли."""
    parsed = urlsplit(endpoint)
    ip = ip_address(parsed.hostname)
    words = [ip.packed[index:index + 4] for index in range(0, len(ip.packed), 4)]
    address = b"".join(word[::-1] if sys.byteorder == "little" else word for word in words).hex().upper()
    target = f"{address}:{parsed.port:04X}"
    table = "/proc/net/tcp" if ip.version == 4 else "/proc/net/tcp6"
    sockets = []
    with open(table, encoding="ascii") as stream:
        next(stream)
        for line in stream:
            fields = line.split()
            if fields[1] == target and fields[3] == "0A":
                sockets.append(int(fields[9]))
    if len(sockets) != 1:
        raise RuntimeErrorCode("runtime_socket_missing")
    return sockets[0]


def _proc_identity(pid: int, endpoint: str) -> dict:
    """Связать PID и аргументы с исполняемым файлом и его собственным сокетом."""
    try:
        if type(pid) is not int or pid <= 1:
            raise ValueError("PID")
        root = Path("/proc") / str(pid)
        record = (root / "stat").read_text()
        start_ticks = int(record.rpartition(")")[2].split()[19])
        argv = (root / "cmdline").read_bytes().rstrip(b"\x00").split(b"\x00")
        binary = (root / "exe").readlink()
        metadata = (root / "exe").stat()
        env = (root / "environ").read_bytes().split(b"\x00")
        visible = [part.split(b"=", 1)[1].decode("ascii") for part in env
                   if part.startswith(b"CUDA_VISIBLE_DEVICES=")]
        inode = _listen_inode(endpoint)
        fd_link = f"socket:[{inode}]"
        owns_socket = False
        with os.scandir(root / "fd") as entries:
            for entry in entries:
                with suppress(FileNotFoundError):
                    if os.readlink(entry.path) == fd_link:
                        owns_socket = True
                        break
        if not owns_socket or len(visible) != 1 or not argv[0]:
            raise ValueError("ownership")
    except (OSError, ValueError, IndexError, UnicodeError):
        raise RuntimeErrorCode("runtime_process_mismatch") from None
    return {
        "pid": pid, "start_ticks": start_ticks, "socket_inode": inode, "binary": str(binary),
        "executable": [metadata.st_dev, metadata.st_ino, metadata.st_size, metadata.st_mtime_ns],
        "argv_sha256": sha256(b"\x00".join(argv)).hexdigest(), "cuda_visible_devices": visible[0],
    }


def matching_process(record: dict, *, visible_devices: str) -> bool:
    """Сравнить живой процесс и слушающий сокет со всеми записанными признаками."""
    try:
        actual = _proc_identity(record["pid"], loopback_origin(record["endpoint"], "runtime.endpoint"))
    except (KeyError, TypeError, ValueError, RuntimeErrorCode):
        return False
    return record.get("cuda_visible_devices") == visible_devices and all(
        record.get(key) == value for key, value in actual.items()
    )


def verify_runtime(record: dict, *, role: str | None = None) -> None:
    """Убедиться, что записи принадлежат текущей загрузке и живым ролям."""
    try:
        roles = record["roles"]
        target = record["target"]
        gpu = record["gpu"]
        if (record["schema_version"] != 1 or record["boot_id"] != _boot_id()
                or set(roles) != set(ROLES) or target not in ("cpu", "cuda132")):
            raise RuntimeErrorCode("runtime_record_invalid")
        visible = "" if target == "cpu" else gpu
        if (target == "cpu" and gpu is not None) or (target == "cuda132" and not _GPU_UUID.fullmatch(gpu or "")):
            raise RuntimeErrorCode("runtime_gpu_identity")
        roles_to_check = (role,) if role is not None else ROLES
        for key in roles_to_check:
            item = roles[key]
            if not matching_process(item, visible_devices=visible):
                raise RuntimeErrorCode("runtime_process_mismatch", role=key)
            if target == "cuda132" and (item["layers_offloaded"] < 1
                    or (key == "describe" and item["projector_backend"] != "CUDA0")):
                raise RuntimeErrorCode("runtime_gpu_offload")
    except (AttributeError, KeyError, TypeError, ValueError):
        raise RuntimeErrorCode("runtime_record_invalid") from None


def read_private_json(path: Path) -> tuple[dict, str]:
    """Прочитать закрытую JSON-запись и хеш именно прочитанных байтов."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as stream:
            details = os.fstat(stream.fileno())
            if not stat.S_ISREG(details.st_mode) or details.st_uid != os.geteuid() or details.st_mode & 0o077:
                raise ValueError("permissions")
            raw = stream.read(_MAX_RECORD + 1)
        if len(raw) > _MAX_RECORD:
            raise ValueError("size")
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("shape")
    except (OSError, ValueError, UnicodeError, RecursionError):
        raise RuntimeErrorCode("runtime_record_unavailable") from None
    return value, sha256(raw).hexdigest()


def write_private_json(path: Path, value: dict) -> None:
    """Опубликовать закрытую запись через атомарное переименование в том же каталоге."""
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".rag-runtime-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(_json_bytes(value))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    except OSError:
        raise RuntimeErrorCode("runtime_record_write") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def runtime_lock(path: Path, *, create: bool = False):
    """Сериализовать запуск, остановку и preflight в закрытом каталоге."""
    try:
        _private_runtime(str(path))
        if create:
            path.mkdir(mode=0o700, exist_ok=True)
        _private_runtime(str(path))
        fd = os.open(path / "runtime.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    except (OSError, ValueError):
        raise RuntimeErrorCode("runtime_directory") from None
    try:
        metadata = os.fstat(fd)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.geteuid() or metadata.st_mode & 0o077:
            raise RuntimeErrorCode("runtime_lock_invalid")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeErrorCode("runtime_lock_busy") from None
        yield
    finally:
        os.close(fd)


def _check_free_ports(endpoints: dict[str, str]) -> None:
    """На короткое время занять все четыре локальных адреса для проверки коллизий."""
    sockets = []
    try:
        for endpoint in endpoints.values():
            parts = urlsplit(endpoint)
            address = ip_address(parts.hostname)
            sock = socket.socket(socket.AF_INET if address.version == 4 else socket.AF_INET6)
            sockets.append(sock)
            # После stop ядро может держать завершённые HTTP-соединения
            # в TIME_WAIT. Проверка listen всё ещё исключает чужой listener.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if address.version == 6:
                sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            sock.bind((parts.hostname, parts.port))
            sock.listen(1)
    except OSError:
        raise RuntimeErrorCode("runtime_endpoint_busy") from None
    finally:
        for sock in sockets:
            sock.close()


def _gpu_environment(target: str, gpu: str | None, layers: int | None) -> tuple[str, list[str]]:
    """Выбрать CPU или один проверенный GPU по UUID и параметру offload."""
    if target == "cpu":
        if gpu is not None or layers is not None:
            raise RuntimeErrorCode("runtime_cpu_gpu_arguments")
        return "", ["--device", "none", "--n-gpu-layers", "0"]
    if target != "cuda132" or not _GPU_UUID.fullmatch(gpu or "") or type(layers) is not int or layers < 1:
        raise RuntimeErrorCode("runtime_gpu_arguments")
    try:
        listing = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], capture_output=True,
            text=True, check=True, timeout=10,
        ).stdout.splitlines()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        raise RuntimeErrorCode("runtime_gpu_unavailable") from None
    if gpu not in {item.strip() for item in listing}:
        raise RuntimeErrorCode("runtime_gpu_unavailable")
    return gpu, ["--device", "CUDA0", "--n-gpu-layers", str(layers)]


def _launch_plan(
    config: RagConfig, bundle: Path, target: str, generator_url: str, gpu: str | None, layers: int | None, threads: int,
) -> dict:
    """Проверить комплект и составить полные аргументы всех четырёх ролей."""
    if type(threads) is not int or threads < 1:
        raise RuntimeErrorCode("runtime_threads")
    bundle = bundle.resolve(strict=True)
    lock_hash = hash_file(config.inference.artifact_lock)
    lock = load_artifact_lock(config.inference.artifact_lock)
    profile = profile_from_lock(lock)
    artifacts = lock["artifacts"]
    visible, device_arguments = _gpu_environment(target, gpu, layers)
    try:
        binary_item = artifacts["llama_cpu" if target == "cpu" else "llama_cuda132"]
        binary = _binary(bundle, binary_item, lock["embedding_profile"]["llama_cpp_commit"])
        weights = {role: _artifact(bundle, artifacts[role]) for role in (*ROLES, "projector")}
    except KeyError:
        raise RuntimeErrorCode("runtime_artifact_manifest") from None
    if hash_file(config.inference.artifact_lock) != lock_hash:
        raise RuntimeErrorCode("runtime_artifact_lock_changed")
    endpoints = {
        "embedding": config.inference.embed_url, "reranker": config.inference.rerank_url,
        "describe": config.inference.describe_url, "generator": loopback_origin(generator_url, "generator_url"),
    }
    _check_free_ports(endpoints)
    arguments = {
        "embedding": ["--embedding", "--pooling", profile.pooling, "--alias", profile.alias,
                      "--embd-normalize", str(profile.normalization)],
        "reranker": ["--reranking"],
        "describe": ["--jinja", "--reasoning", "off", "--mmproj", str(weights["projector"])],
        "generator": ["--jinja", "--reasoning", "off"],
    }
    if target == "cpu":
        arguments["describe"].append("--no-mmproj-offload")
    commands = {}
    for key, endpoint in endpoints.items():
        parsed = urlsplit(endpoint)
        commands[key] = [
            str(binary), "--model", str(weights[key]), "--host", parsed.hostname, "--port", str(parsed.port),
            "--threads", str(threads), "--parallel", "1", "--offline", "--no-webui",
            "--ctx-size", str(profile.context_size if key == "embedding" else 4096),
            *device_arguments, *arguments[key],
        ]
    return {
        "schema_version": 1, "boot_id": _boot_id(), "runtime_id": str(uuid4()), "target": target, "gpu": gpu,
        "profile_id": profile.profile_id, "binary_sha256": binary_item["sha256"], "artifact_lock_sha256": lock_hash,
        "visible": visible, "endpoints": endpoints, "commands": commands,
    }


def _drain_startup(stream, accepting: Event, evidence: dict) -> None:
    """Разбирать только разрешённые признаки запуска и отбрасывать остальной вывод."""
    with stream:
        while line := stream.readline(8192):
            if not accepting.is_set():
                continue
            if match := _LAYER_LOG.search(line):
                evidence["layers_offloaded"] = int(match[1])
            if match := _PROJECTOR_LOG.search(line):
                evidence["projector_backend"] = match[1].decode("ascii")


def _wait_role(process: subprocess.Popen, endpoint: str, deadline: float, cancelled: Event) -> None:
    """Дождаться готовности принадлежащего дочернему процессу HTTP-сокета."""
    while not cancelled.is_set() and process.poll() is None and monotonic() < deadline:
        try:
            _proc_identity(process.pid, endpoint)
            data = request_json(endpoint, "GET", "/health", min(deadline, monotonic() + 1))
        except (LocalHTTPError, RuntimeErrorCode):
            data = None
        if data is not None and data.get("status") == "ok":
            return
        cancelled.wait(0.10)
    raise RuntimeErrorCode("runtime_role_startup")


def _terminate_own(process: subprocess.Popen) -> None:
    """Завершить дочерний процесс текущей попытки и дождаться освобождения ресурсов."""
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def supervise() -> None:
    """Удерживать каналы моделей и принимать решение родителя о публикации запуска.

    До подтверждения запуск принадлежит одной попытке. EOF на её канале
    отменяет запуск. После подтверждения дочерний наблюдатель отбрасывает
    вывод и освобождает процессы при остановке.
    """
    cancelled = Event()
    processes = []

    def cancel(_signal: int, _frame) -> None:
        """Сообщить циклу запуска о завершении родительской попытки."""
        cancelled.set()

    signal.signal(signal.SIGTERM, cancel)
    try:
        plan = json.loads(sys.stdin.buffer.readline(_MAX_RECORD))
        environment = {"LANG": "C.UTF-8", "CUDA_VISIBLE_DEVICES": plan["visible"], "HF_HUB_OFFLINE": "1"}
        roles = {}
        startup_deadline = monotonic() + 240
        for key in ROLES:
            if cancelled.is_set():
                raise RuntimeErrorCode("runtime_cancelled")
            command = plan["commands"][key]
            endpoint = plan["endpoints"][key]
            options = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "env": environment}
            process = subprocess.Popen(command, **options)
            processes.append(process)
            evidence = {"layers_offloaded": 0, "projector_backend": None}
            accepting = Event()
            accepting.set()
            Thread(target=_drain_startup, args=(process.stdout, accepting, evidence), daemon=True).start()
            _wait_role(process, endpoint, startup_deadline, cancelled)
            accepting.clear()

            identity = _proc_identity(process.pid, endpoint)
            expected = sha256(b"\x00".join(os.fsencode(item) for item in command)).hexdigest()
            if identity["argv_sha256"] != expected or identity["binary"] != command[0]:
                raise RuntimeErrorCode("runtime_argv_mismatch")
            roles[key] = {"endpoint": endpoint, "argv": command, **identity, **evidence, "ready": True}
        record = {key: value for key, value in plan.items() if key not in ("visible", "endpoints", "commands")}
        record["roles"] = roles
        verify_runtime(record)
        sys.stdout.buffer.write(_json_bytes(record) + b"\n")
        sys.stdout.buffer.flush()
        if sys.stdin.buffer.readline(16) == b"commit\n":
            while not cancelled.wait(0.25) and any(process.poll() is None for process in processes):
                pass
    finally:
        for process in reversed(processes):
            _terminate_own(process)


def launch(
    config: RagConfig, bundle: Path, target: str, generator_url: str, *,
    gpu: str | None = None, layers: int | None = None, threads: int = 4,
) -> dict:
    """Опубликовать одну запись только после подтверждения всех четырёх ролей."""
    runtime = config.inference.runtime_dir
    with runtime_lock(runtime, create=True):
        plan = _launch_plan(config, bundle, target, generator_url, gpu, layers, threads)
        process = subprocess.Popen(
            [sys.executable, "-m", "mcp_rag_tool.check", "_supervise"], start_new_session=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        committed = False
        published = False
        try:
            process.stdin.write(_json_bytes(plan) + b"\n")
            process.stdin.flush()
            if not select([process.stdout], [], [], 245)[0]:
                raise RuntimeErrorCode("runtime_startup_timeout")
            raw = process.stdout.readline(_MAX_RECORD + 1)
            if not raw or len(raw) > _MAX_RECORD:
                raise RuntimeErrorCode("runtime_role_startup")
            record = json.loads(raw)
            if record.get("runtime_id") != plan["runtime_id"]:
                raise RuntimeErrorCode("runtime_identity")
            verify_runtime(record)
            write_private_json(runtime / RUNTIME_FILE, record)
            published = True
            process.stdin.write(b"commit\n")
            process.stdin.flush()
            committed = True
            # При запуске из теста или библиотеки вызывающий процесс
            # продолжает жить. Он забирает статус наблюдателя после stop.
            Thread(target=process.wait, daemon=True).start()
            return record
        except (OSError, ValueError):
            raise RuntimeErrorCode("runtime_launch_failed") from None
        finally:
            with suppress(BrokenPipeError):
                process.stdin.close()
            process.stdout.close()
            if not committed:
                if published:
                    (runtime / RUNTIME_FILE).unlink(missing_ok=True)
                _terminate_own(process)


def stop(runtime: Path) -> None:
    """Остановить только экземпляры с прежней идентичностью по устойчивым pidfd."""
    with runtime_lock(runtime):
        path = runtime / RUNTIME_FILE
        if not path.exists():
            return
        record, _ = read_private_json(path)
        if record.get("boot_id") == _boot_id():
            visible = "" if record.get("target") == "cpu" else record.get("gpu")
            for role in ROLES:
                item = record.get("roles", {}).get(role, {})
                pid = item.get("pid")
                if type(pid) is not int or pid <= 1:
                    continue
                try:
                    fd = os.pidfd_open(pid)
                except ProcessLookupError:
                    continue
                try:
                    if matching_process(item, visible_devices=visible):
                        try:
                            signal.pidfd_send_signal(fd, signal.SIGTERM)
                            if not select([fd], [], [], 5)[0]:
                                signal.pidfd_send_signal(fd, signal.SIGKILL)
                                if not select([fd], [], [], 5)[0]:
                                    raise RuntimeErrorCode("runtime_stop_timeout")
                        except ProcessLookupError:
                            pass
                finally:
                    os.close(fd)
        (runtime / ATTESTATION_FILE).unlink(missing_ok=True)
        path.unlink()


@dataclass(frozen=True)
class Attestation:
    """Отпечатки связанных файлов для одной проверенной конфигурации процессов."""

    profile_id: str
    runtime_id: str
    runtime_sha256: str
    artifact_lock_sha256: str
    attestation_sha256: str


def check_runtime_config(config: RagConfig, record: dict, *, generator_url: str | None = None) -> None:
    """Сопоставить адреса ролей из доверенного TOML с опубликованным запуском."""
    try:
        roles = record["roles"]
        endpoints = {
            "embedding": config.inference.embed_url,
            "reranker": config.inference.rerank_url,
            "describe": config.inference.describe_url,
            "generator": generator_url,
        }
        if any(expected is not None and roles[role]["endpoint"] != expected
               for role, expected in endpoints.items()):
            raise RuntimeErrorCode("runtime_endpoint_mismatch")
    except (KeyError, TypeError):
        raise RuntimeErrorCode("runtime_record_invalid") from None


def verify_attestation(config: RagConfig, *, role: str | None = None) -> Attestation:
    """Проверить аттестацию, ведомость и живой процесс перед или после операции.

    Проверка отдельной роли также проверяет эмбеддер. При переключении
    процесса новый успешный preflight даёт другой отпечаток.
    """
    runtime_dir = config.inference.runtime_dir
    _private_runtime(str(runtime_dir))
    record, record_sha256 = read_private_json(runtime_dir / RUNTIME_FILE)
    proof, proof_sha256 = read_private_json(runtime_dir / ATTESTATION_FILE)
    lock_sha256 = hash_file(config.inference.artifact_lock)
    try:
        identity = record["profile_id"], record["runtime_id"], record_sha256, lock_sha256
        if (proof["schema_version"] != 1 or record["artifact_lock_sha256"] != lock_sha256
                or identity != (proof["profile_id"], proof["runtime_id"], proof["runtime_sha256"],
                                proof["artifact_lock_sha256"])):
            raise RuntimeErrorCode("runtime_attestation_mismatch")
    except (KeyError, TypeError):
        raise RuntimeErrorCode("runtime_attestation_invalid") from None
    check_runtime_config(config, record)
    verify_runtime(record, role=role)
    if role is not None and role != "embedding":
        verify_runtime(record, role="embedding")
    return Attestation(*identity, proof_sha256)
