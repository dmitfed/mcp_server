"""Оркестрация контрольных сценариев на временных экземплярах RAG."""

from contextlib import suppress
from hashlib import file_digest
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from time import monotonic

from .model_runtime import RUNTIME_FILE, RuntimeErrorCode, stop


_SUITES = (
    (("SC-001", "SC-002"), ("test_documents",)),
    (("SC-004", "SC-006", "SC-007", "SC-008"), ("test_publication", "test_tools", "test_snapshot")),
    (("SC-007",), ("test_code",)),
    (("SC-008",), ("test_inference", "test_ranking", "test_acceptance")),
)
_SUITE_TIMEOUT_SECONDS = 900


def _verified_tests(bundle: Path) -> Path:
    """Разрешить запуск только сценариев из проверенного офлайн-комплекта."""
    directory = bundle / "acceptance-tests"
    records = {}
    for line in (bundle / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        if relative.startswith("acceptance-tests/"):
            records[relative] = digest
    files = [path for path in directory.rglob("*") if path.is_file()]
    if not records or {path.relative_to(bundle).as_posix() for path in files} != records.keys():
        raise RuntimeErrorCode("acceptance_tests_manifest")
    for path in files:
        if path.is_symlink() or not path.resolve().is_relative_to(directory):
            raise RuntimeErrorCode("acceptance_tests_path")
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != records[path.relative_to(bundle).as_posix()]:
                raise RuntimeErrorCode("acceptance_tests_digest")
    return directory


def _run_suite(workspace: Path, code: Path, environment: dict, modules: tuple[str, ...]) -> dict:
    """Дождаться сценариев и завершить их процессы при таймауте или прерывании."""
    started = monotonic()
    with TemporaryDirectory(dir=workspace) as directory, TemporaryFile() as output:
        status = "failed"
        count = 0
        failures = []
        environment = {**environment, "TMPDIR": directory}
        with subprocess.Popen(
            [sys.executable, "-m", "unittest", "-v", *modules], env=environment, cwd=code,
            stdout=subprocess.DEVNULL, stderr=output, start_new_session=True,
        ) as process:
            try:
                status_code = process.wait(timeout=_SUITE_TIMEOUT_SECONDS)
                output.seek(0)
                summary = output.read().decode("utf-8", errors="replace")
                runs = re.search(r"^Ran (\d+) tests? in ", summary, re.MULTILINE)
                count = int(runs[1]) if runs else 0
                # Для разбора отчёта достаточно имён сценариев. Трассировки
                # исключений и тестовые значения в отчёт не записываем.
                failures = re.findall(r"^(?:FAIL|ERROR): \w+ \(([\w.]+)\)$", summary, re.MULTILINE)
                if status_code == 0 and count:
                    status = "skipped" if "skipped=" in summary else "passed"
            except subprocess.TimeoutExpired:
                status = "timeout"
            finally:
                if process.poll() is None:
                    # SIGINT даёт unittest возможность выполнить finally.
                    # При зависании останавливаем всю созданную им группу.
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGINT)
                    with suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=8)
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                # Наблюдатели моделей запускаются в собственных сессиях.
                # При аварийном выходе у них остаются записи во временном корне.
                for record in Path(directory).rglob(RUNTIME_FILE):
                    try:
                        stop(record.parent)
                    except (OSError, RuntimeErrorCode):
                        status = "cleanup_failed"
    return {"modules": modules, "status": status, "tests": count, "failures": failures,
            "seconds": monotonic() - started}


def run_cpu_suites(bundle: Path, fixtures: Path) -> tuple[dict[str, bool], list[dict]]:
    """Выполнить изолированные группы с общими данными, переданными оператором."""
    tests = _verified_tests(bundle)
    fixtures = fixtures.resolve(strict=True)
    checks = {}
    suites = []
    with TemporaryDirectory(prefix="mcp-rag-suites-") as directory:
        workspace = Path(directory)
        code = workspace / "acceptance-tests"
        code.mkdir()
        # Копируем только проверенные сценарии. Fixtures и манифесты остаются
        # в комплекте. Относительные пути совпадают с деревом репозитория.
        for path in tests.glob("*.py"):
            shutil.copyfile(path, code / path.name)
        (code / "fixtures").symlink_to(fixtures, target_is_directory=True)
        (workspace / "rag-module.json").symlink_to(bundle / "rag-module.json")
        (workspace / "examples").symlink_to(bundle / "examples", target_is_directory=True)
        environment = {
            **os.environ, "PYTHONPATH": str(code), "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
            "MCP_RAG_PROBE_LLAMA": str(bundle), "MCP_RAG_PROBE_QDRANT": str(bundle / "bin/qdrant"),
            "MCP_RAG_PROBE_MODELS_ROOT": str(bundle / "models"), "MCP_RAG_PROBE_RASTER_WORD": str(bundle),
            "MCP_RAG_PROBE_WORD_FIXTURES": str(fixtures), "MCP_RAG_PROBE_PDF": "1", "MCP_RAG_PROBE_WRITER": "1",
            "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True", "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "1",
        }
        environment.pop("MCP_RAG_CONFIG", None)
        for criteria, modules in _SUITES:
            result = _run_suite(workspace, code, environment, modules)
            suites.append({**result, "checks": criteria})
            for check in criteria:
                checks[check] = checks.get(check, True) and result["status"] == "passed"
    return checks, suites
