#!/usr/bin/env python3
"""Собрать комплект для офлайн-установки на Debian с зафиксированными хешами."""

import argparse
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


PROJECT = Path(__file__).resolve().parents[1]
ASSETS = {
    "engine/llama-b12359-bin-ubuntu-x64.tar.gz": "0bc1f091e8916102b6d8f2cf944233a620e90a0f856c72d0ce41150c65c2e72e",
    "model/Qwen3-4B-Q4_K_M.gguf": "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
}


def sha256(path: Path) -> str:
    """Вычислить SHA-256 потоковым чтением, в том числе для большого файла GGUF."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_lock(wheelhouse: Path, output: Path, *, rag: bool = False) -> None:
    """Зафиксировать имена, точные версии и SHA-256 из собранного wheelhouse.

    Имена и версии берутся из метаданных внутри wheel. Для каждого пакета
    допускается один wheel, а wheel самого проекта должен быть в комплекте.
    Сортировка делает порядок строк стабильным.
    """
    requirements = {}
    for wheel in sorted(wheelhouse.glob("*.whl")):
        with ZipFile(wheel) as archive:
            # Некоторые колёса включают METADATA вендорных пакетов.
            # Используем только каталог распределения в корне архива.
            (metadata,) = [name for name in archive.namelist()
                           if name.count("/") == 1 and name.endswith(".dist-info/METADATA")]
            info = BytesParser().parsebytes(archive.read(metadata), headersonly=True)
        name = re.sub(r"[-_.]+", "-", info["Name"]).lower()
        if name in requirements:
            raise ValueError(f"wheelhouse contains more than one wheel for {name}")
        requirements[name] = f"{name}=={info['Version']} --hash=sha256:{sha256(wheel)}"
    if "mcp-offline-core" not in requirements:
        raise ValueError("wheelhouse does not contain the project wheel")
    if rag and "mcp-rag-tool" not in requirements:
        raise ValueError("wheelhouse does not contain the RAG wheel")
    output.write_text("".join(requirements[name] + "\n" for name in sorted(requirements)))


def rag_inputs(inputs: Path, destination: Path, cuda_manifest: Path | None) -> list[str]:
    """Скопировать только закреплённые модели, системные файлы и контрольные данные RAG.

    Пакеты Debian подготавливаются вместе с замыканием зависимостей от
    целевого базового образа. В сборку попадают сами DEB, их версии и
    контрольные суммы. Веса, библиотеки движка и исходники Word сверяются
    с ведомостями до включения в комплект.
    """
    source = inputs / "rag"
    fixtures = PROJECT / "tools/rag/tests/fixtures"
    lock = json.loads((fixtures / "artifacts.lock.json").read_text())
    if cuda_manifest is not None:
        cuda = json.loads(cuda_manifest.read_text())
        lock["artifacts"]["llama_cuda132"] = cuda["artifacts"]["llama_cuda132"]
        if lock["artifacts"]["llama_cuda132"]["revision"] != lock["embedding_profile"]["llama_cpp_commit"]:
            raise ValueError("CUDA binary commit does not match")
    system = source / "debs"
    if not (source / "licenses").is_dir() or not any(system.glob("*.deb")):
        raise ValueError("prepared RAG licenses and Debian packages are required")
    closure = dict(line.split("=", 1) for line in (system / "closure.lock").read_text().splitlines() if line)
    for name, version in lock["debian_packages"].items():
        if closure.get(name) != version:
            raise ValueError(f"native closure must include {name}={version}")
    input_wheels = source / "python-wheels"
    for item in {**lock["python_packages"], **lock["docling_cpu_wheels"]}.values():
        wheel = input_wheels / item["wheel"]
        if not wheel.is_file() or sha256(wheel) != item["sha256"]:
            raise ValueError(f"missing or mismatched wheel {wheel.name}")
    shutil.copytree(fixtures, destination / "fixtures", ignore=shutil.ignore_patterns("__pycache__"))
    (destination / "artifacts.lock.json").write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n")

    def copy_checked(origin: Path, target: Path, checksum: str) -> None:
        """Проверить байты одного входа и сохранить их с исходными разрешениями."""
        if sha256(origin) != checksum:
            raise ValueError(f"checksum mismatch for {origin.name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origin, target)

    for item in lock["artifacts"].values():
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("artifact path outside the bundle")
        if "sha256" in item:
            copy_checked(source / "bundle" / relative, destination / relative, item["sha256"])
        members = {**{relative / key: val for key, val in item.get("files", {}).items()},
                   **{relative.parent / key: val for key, val in item.get("libraries", {}).items()}}
        for member, digest in members.items():
            if member.is_absolute() or ".." in member.parts:
                raise ValueError("artifact member outside the bundle")
            copy_checked(source / "bundle" / member, destination / member, digest)

    for record in json.loads((fixtures / "documents.json").read_text()).values():
        if isinstance(record, dict) and "source" in record and "sha256" in record and "file" in record:
            relative = Path(record["file"])
            copy_checked(source / "word-fixtures" / relative, destination / "fixtures" / relative, record["sha256"])
    runtime_tests = destination / "acceptance-tests"
    runtime_tests.mkdir()
    for path in (PROJECT / "tools/rag/tests").glob("*.py"):
        shutil.copy2(path, runtime_tests / path.name)
    shutil.copytree(destination / "fixtures", runtime_tests / "fixtures")
    shutil.copy2(PROJECT / "tools/rag/rag-module.json", destination / "rag-module.json")
    shutil.copytree(source / "licenses", destination / "licenses")
    debs = list(system.glob("*.deb"))
    installed = {}
    (destination / "debs").mkdir()
    for deb in debs:
        meta = subprocess.check_output(["dpkg-deb", "-f", str(deb), "Package", "Version"], text=True)
        fields = dict(line.split(": ", 1) for line in meta.splitlines())
        name, version = fields["Package"], fields["Version"]
        if closure.get(name) == version:
            if name in installed:
                raise ValueError(f"duplicate Debian package {name}")
            installed[name] = version
            shutil.copy2(deb, destination / "debs" / deb.name)
    for name, version in closure.items():
        if installed.get(name) != version:
            raise ValueError(f"missing locked Debian package {name}={version}")
    (destination / "debian-packages.txt").write_text("".join(f"{name}={version}\n"
                                                          for name, version in sorted(installed.items())))

    return ["--no-index", "--no-build-isolation", "--find-links", str(input_wheels)]


def build_rag_wheels(wheelhouse: Path, options: list[str]) -> None:
    """Собрать ядро и RAG из чистых исходников и сверить содержимое колеса RAG.

    Локальные артефакты build и egg-info могут содержать файлы прежней
    сборки. Временный исходный каталог исключает их попадание в wheel,
    а сверка проверяет все упакованные функции перед выпуском комплекта.
    """
    with TemporaryDirectory(prefix="mcp-rag-source-") as temporary:
        workspace = Path(temporary)
        core, rag = workspace / "core", workspace / "rag"
        core.mkdir()
        rag.mkdir()
        package = PROJECT / "tools/rag"
        shutil.copy2(PROJECT / "pyproject.toml", core)
        shutil.copy2(package / "pyproject.toml", rag)
        shutil.copy2(package / "rag-module.json", rag)
        excluded = shutil.ignore_patterns("__pycache__", "*.egg-info")
        shutil.copytree(PROJECT / "src", core / "src", ignore=excluded)
        shutil.copytree(package / "mcp_rag_tool", rag / "mcp_rag_tool", ignore=excluded)
        subprocess.run(
            [sys.executable, "-m", "pip", "wheel", "--no-cache-dir", "--only-binary=:all:",
             "--wheel-dir", str(wheelhouse), *options, str(core), str(rag)],
            check=True,
        )
        (wheel,) = wheelhouse.glob("mcp_rag_tool-*.whl")
        with ZipFile(wheel) as archive:
            for source in (rag / "mcp_rag_tool").rglob("*.py"):
                path = source.relative_to(rag).as_posix()
                if archive.read(path) != source.read_bytes():
                    raise ValueError(f"packaged Python source differs: {path}")


def assemble(arguments, destination: Path) -> None:
    """Собрать файлы выбранного этапа и зафиксировать полный список хешей."""
    # Новый каталог исключает смешивание wheel разных сборок с той же версией.
    destination.mkdir()
    wheelhouse = destination / "wheelhouse"
    wheelhouse.mkdir()
    if arguments.stage == "rag":
        extras = rag_inputs(arguments.inputs, destination, arguments.cuda_manifest)
        build_rag_wheels(wheelhouse, extras)
    else:
        subprocess.run(
            [sys.executable, "-m", "pip", "wheel", "--no-cache-dir", "--only-binary=:all:",
             "--wheel-dir", str(wheelhouse), str(PROJECT)],
            check=True,
        )
    write_lock(wheelhouse, destination / "requirements.lock", rag=arguments.stage == "rag")

    image_packages = subprocess.check_output(
        ["dpkg-query", "-W", "-f=${binary:Package}=${Version}\n"], text=True,
    )
    release = Path("/etc/os-release").read_text()
    (destination / "base-image.txt").write_text(
        f"Image: {arguments.image_id}\nPython: {sys.version.split()[0]}\n{release}\n{image_packages}"
    )
    (destination / "examples").mkdir()
    for name in ("empty.toml",) if arguments.stage == "core" else ("empty.toml", "demo.toml", "demo-module.json"):
        shutil.copy2(PROJECT / "examples" / name, destination / "examples" / name)
    if arguments.stage == "core":
        (destination / "tests").mkdir()
        shutil.copy2(PROJECT / "tests/test_mcp_http.py", destination / "tests/test_mcp_http.py")
        fixtures = PROJECT / "tests/fixtures"
        if fixtures.is_dir():
            shutil.copytree(fixtures, destination / "tests/fixtures", ignore=shutil.ignore_patterns("__pycache__"))
    else:
        shutil.copytree(PROJECT / "tests", destination / "tests", ignore=shutil.ignore_patterns("__pycache__"))
    if arguments.stage == "release":
        for name in ASSETS:
            target = destination / name
            target.parent.mkdir(exist_ok=True)
            shutil.copy2(arguments.inputs / name, target)

    files = sorted(path for path in destination.rglob("*") if path.is_file())
    (destination / "SHA256SUMS").write_text(
        "".join(f"{sha256(path)}  {path.relative_to(destination).as_posix()}\n" for path in files)
    )


def main() -> None:
    """Подготовить проверяемый комплект для переноса и опубликовать его целиком."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--image-id", required=True, help="identifier of the prepared Debian base image")
    parser.add_argument("--stage", choices=("core", "modules", "release", "rag"), default="release")
    parser.add_argument("--inputs", type=Path, default=PROJECT / "offline-kit-inputs")
    parser.add_argument("--cuda-manifest", type=Path, help="добавить закреплённый CUDA-бинарник к RAG-комплекту")
    arguments = parser.parse_args()
    if arguments.cuda_manifest is not None and arguments.stage != "rag":
        parser.error("--cuda-manifest требует --stage rag")
    destination = arguments.destination.resolve()
    if arguments.stage == "release":
        for name, digest in ASSETS.items():
            if sha256(arguments.inputs / name) != digest:
                parser.error(f"checksum mismatch for {name}")
    if arguments.stage == "rag":
        if destination.exists():
            parser.error("каталог комплекта уже существует")
        try:
            with TemporaryDirectory(prefix=".rag-build-", dir=destination.parent) as temporary:
                staged = Path(temporary) / "bundle"
                assemble(arguments, staged)
                staged.rename(destination)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            parser.exit(1, str(error) + "\n")
    else:
        assemble(arguments, destination)


if __name__ == "__main__":
    main()
