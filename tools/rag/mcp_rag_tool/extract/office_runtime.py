"""Преобразование снимков Word через системный UNO в отдельной песочнице."""

from contextlib import suppress
from io import BytesIO
from pathlib import Path
import os
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from zipfile import ZipFile


class OfficeRuntimeError(RuntimeError):
    """Зафиксированный сбой конвертера, пригодный для локальной диагностики."""


_BWRAP = "/usr/bin/bwrap"
_PYTHON = "/usr/bin/python3"
# Штатный загрузчик повторно поднимает Writer после создания нового профиля.
_WRITER = "/usr/lib/libreoffice/program/oosplash"
_SOURCE_SUFFIXES = {".doc", ".docx"}
_PROBE_TEXT = "MCP RAG office runtime probe"
_CONTENT_TYPES = b"""<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""
_RELATIONSHIPS = b"""<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"
Target="word/document.xml"/>
</Relationships>"""


def _sandbox_command(snapshot: Path, output_dir: Path) -> list[str]:
    """Собрать команду с разрешёнными ресурсами для нового пространства имён.

    Системные библиотеки, шрифты и входной файл монтируются только для
    чтения. UNO использует приватный канал во временной файловой системе.
    Родитель получает только результат из отдельно смонтированного каталога.
    """
    command = [
        _BWRAP, "--unshare-user", "--unshare-pid", "--unshare-ipc",
        "--unshare-net", "--unshare-uts", "--die-with-parent", "--new-session",
        "--cap-drop", "ALL", "--clearenv", "--proc", "/proc", "--dev", "/dev",
        "--tmpfs", "/tmp", "--dir", "/tmp/home", "--dir", "/tmp/runtime",
        "--dir", "/run", "--dir", "/work",
        "--setenv", "HOME", "/tmp/home", "--setenv", "USER", "converter",
        "--setenv", "TMPDIR", "/tmp", "--setenv", "XDG_RUNTIME_DIR", "/tmp/runtime",
        "--setenv", "LANG", "C.UTF-8", "--setenv", "SAL_USE_VCLPLUGIN", "svp",
        "--ro-bind", "/usr/lib", "/usr/lib", "--symlink", "usr/lib", "/lib",
        "--ro-bind-try", "/usr/lib64", "/usr/lib64", "--symlink", "usr/lib64", "/lib64",
        "--ro-bind", "/usr/share/libreoffice", "/usr/share/libreoffice",
        "--ro-bind-try", "/etc/libreoffice", "/etc/libreoffice",
        "--ro-bind-try", "/usr/share/fonts", "/usr/share/fonts",
        "--ro-bind-try", "/usr/share/fontconfig", "/usr/share/fontconfig",
        "--ro-bind-try", "/etc/fonts", "/etc/fonts",
        "--ro-bind", _PYTHON, _PYTHON,
        "--ro-bind", str(Path(__file__).resolve()), "/work/office_runtime.py",
        "--ro-bind", str(snapshot), f"/work/{snapshot.name}",
        "--bind", str(output_dir), "/work/output",
        "--chdir", "/work", "--",
        _PYTHON, "-I", "/work/office_runtime.py",
        f"/work/{snapshot.name}", "/work/output/converted.docx",
    ]
    return command


def _read_output(path: Path, limit: int) -> bytes:
    """Прочитать обычный файл результата с ограничением длины.

    Флаг O_NOFOLLOW исключает переход по ссылке, даже если процесс в
    песочнице смог создать её вместо ожидаемого файла результата.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            details = os.fstat(stream.fileno())
            if not stat.S_ISREG(details.st_mode) or not 0 < details.st_size <= limit:
                raise OfficeRuntimeError("office_output_size")
            content = stream.read(limit + 1)
    except OSError:
        raise OfficeRuntimeError("office_output_missing") from None
    if not 0 < len(content) <= limit:
        raise OfficeRuntimeError("office_output_size")
    return content


def convert_word_snapshot(
    content: bytes, *, suffix: str, timeout: float, max_output_bytes: int,
) -> bytes:
    """Преобразовать копию DOC или DOCX в нормализованные байты DOCX.

    Операторская система предоставляет Bubblewrap, LibreOffice и системный
    Python с UNO. Конвертация выполняется только через песочницу. Ошибка
    проверки либо таймаут возвращают безопасный код без вывода LibreOffice.
    """
    if suffix not in _SOURCE_SUFFIXES:
        raise ValueError("unsupported Word snapshot suffix")
    if timeout <= 0 or max_output_bytes <= 0:
        raise ValueError("conversion limits must be positive")
    with TemporaryDirectory(prefix="mcp-rag-office-") as temporary:
        root = Path(temporary)
        source = root / f"snapshot{suffix}"
        source.write_bytes(content)
        output_dir = root / "output"
        output_dir.mkdir(mode=0o700)
        try:
            subprocess.run(
                _sandbox_command(source, output_dir),
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, check=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            raise OfficeRuntimeError("office_timeout") from None
        except (OSError, subprocess.CalledProcessError):
            raise OfficeRuntimeError("office_isolation_or_conversion") from None
        return _read_output(output_dir / "converted.docx", max_output_bytes)


def _probe_document() -> bytes:
    """Собрать минимальный DOCX для проверки UNO до инициализации корпуса."""
    body = (
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p><w:r><w:t>{_PROBE_TEXT}</w:t></w:r></w:p></w:body></w:document>"
    )
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr("[Content_Types].xml", _CONTENT_TYPES)
        archive.writestr("_rels/.rels", _RELATIONSHIPS)
        archive.writestr("word/document.xml", body)
    return data.getvalue()


def probe_office(*, timeout: float = 15) -> None:
    """Проверить фактическую конвертацию Writer через тот же изолированный путь."""
    result = convert_word_snapshot(
        _probe_document(), suffix=".docx", timeout=timeout, max_output_bytes=1024 * 1024,
    )
    with ZipFile(BytesIO(result)) as archive:
        text = archive.read("word/document.xml").decode("utf-8")
    if _PROBE_TEXT not in text:
        raise OfficeRuntimeError("office_probe_mismatch")


def _uno_property(uno, name: str, value):
    """Заполнить значение UNO PropertyValue с точным именем параметра загрузки."""
    property_value = uno.createUnoStruct("com.sun.star.beans.PropertyValue")
    property_value.Name = name
    property_value.Value = value
    return property_value


def _connect_writer(uno, process: subprocess.Popen):
    """Дождаться UNO-канала дочернего Writer в отдельной файловой системе."""
    context = uno.getComponentContext()
    resolver = context.ServiceManager.createInstanceWithContext(
        "com.sun.star.bridge.UnoUrlResolver", context,
    )
    no_connection = uno.getClass("com.sun.star.connection.NoConnectException")
    deadline = monotonic() + 10
    while monotonic() < deadline and process.poll() is None:
        try:
            return resolver.resolve("uno:pipe,name=mcp_rag_office;urp;StarOffice.ComponentContext")
        except no_connection:
            sleep(0.05)
    raise OfficeRuntimeError("office_connect_failed")


def _convert_in_sandbox(source: str, destination: str) -> None:
    """Загрузить снимок через UNO с фиксированными запретами и записать DOCX.

    Метод вызывается системным Python внутри Bubblewrap. Инициализация
    профиля и механизм связи с Writer принадлежат тому же изолированному
    процессу. Параметры запрета макросов и внешнего обновления задаются до
    передачи документа на разбор.
    """
    import uno

    command = [
        _WRITER, "-env:UserInstallation=file:///tmp/writer-profile",
        "--headless", "--norestore",
        "--accept=pipe,name=mcp_rag_office;urp;StarOffice.ServiceManager",
    ]
    with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as process:
        try:
            context = _connect_writer(uno, process)
            desktop = context.ServiceManager.createInstanceWithContext(
                "com.sun.star.frame.Desktop", context,
            )
            protected_modes = {
                "MacroExecutionMode": uno.getConstantByName("com.sun.star.document.MacroExecMode.NEVER_EXECUTE"),
                "UpdateDocMode": uno.getConstantByName("com.sun.star.document.UpdateDocMode.NO_UPDATE"),
            }
            load_options = (
                _uno_property(uno, "Hidden", True),
                _uno_property(uno, "ReadOnly", True),
                *(_uno_property(uno, name, mode) for name, mode in protected_modes.items()),
            )
            document = desktop.loadComponentFromURL(
                uno.systemPathToFileUrl(source), "_blank", 0, load_options,
            )
            if document is None or not document.supportsService("com.sun.star.text.TextDocument"):
                raise OfficeRuntimeError("office_document_type")
            try:
                # Принимаем результат только при подтверждённых параметрах UNO
                # и запрете исполнения макросов в загруженной модели документа.
                accepted_modes = {arg.Name: arg.Value for arg in document.getArgs()}
                if document.AllowMacroExecution or any(
                    accepted_modes.get(name) != mode for name, mode in protected_modes.items()
                ):
                    raise OfficeRuntimeError("office_protection_not_applied")
                document.storeToURL(uno.systemPathToFileUrl(destination), (
                    _uno_property(uno, "FilterName", "Office Open XML Text"),
                ))
            finally:
                document.close(True)
        finally:
            # Завершаем только свой Writer. При жёстком таймауте его
            # пространство PID удаляет Bubblewrap вместе с дочерними процессами.
            with suppress(ProcessLookupError):
                process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    _convert_in_sandbox(*sys.argv[1:])
