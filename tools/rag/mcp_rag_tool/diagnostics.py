"""Локальный журнал фиксированных событий RAG без пользовательского содержимого."""

from datetime import datetime, timezone
from enum import StrEnum
import fcntl
import json
import os
from pathlib import Path
import stat
from uuid import UUID


class Operation(StrEnum):
    """Внутренние имена операций MCP и команд оператора."""

    INDEX = "rag_index"
    SEARCH = "rag_search"
    GET = "rag_get"
    LAUNCH = "launch"
    STOP = "stop"
    PREFLIGHT = "preflight"
    ACCEPTANCE = "acceptance"
    INIT = "init"
    EXCLUDE = "exclude"
    REBUILD = "rebuild"
    PRUNE_INDEX = "prune-index"
    BACKUP = "backup"


class Stage(StrEnum):
    """Этапы, которым принадлежат диагностические события."""

    CONFIGURATION = "configuration"
    ACCESS = "access"
    SNAPSHOT = "snapshot"
    EXTRACTION = "extraction"
    SQLITE = "sqlite"
    QDRANT = "qdrant"
    DESCRIPTION = "description"
    EMBEDDING = "embedding"
    PROFILE = "profile"
    RERANKING = "reranking"
    GENERATION = "generation"
    PUBLICATION = "publication"
    BUDGET = "budget"


class Code(StrEnum):
    """Воспроизводимые коды, пригодные для записи в журнал и отчёт."""

    INVALID_CONFIGURATION = "invalid_configuration"
    ACCESS_DENIED = "access_denied"
    SOURCE_UNAVAILABLE = "source_unavailable"
    SOURCE_CHANGED = "source_changed"
    EXTRACTION_FAILED = "extraction_failed"
    PARTIAL_EXTRACTION = "partial_extraction"
    SQLITE_FAILED = "sqlite_failed"
    QDRANT_FAILED = "qdrant_failed"
    INTEGRITY_ERROR = "integrity_error"
    DESCRIPTION_FAILED = "description_failed"
    EMBEDDING_FAILED = "embedding_failed"
    PROFILE_MISMATCH = "profile_mismatch"
    RUNTIME_CHANGED = "runtime_changed"
    RERANKING_FAILED = "reranking_failed"
    GENERATION_FAILED = "generation_failed"
    BUDGET_EXCEEDED = "budget_exceeded"
    TIMEOUT = "timeout"
    OK = "ok"


def record_event(
    path: Path, operation: Operation, stage: Stage, code: Code, *, call_id: UUID | None = None,
) -> bool:
    """Добавить строку JSON с временем UTC и полями из закрытого набора.

    Вызывающий компонент передаёт только служебный UUID. Межпроцессная
    блокировка удерживает границу записи JSONL. Недоступность журнала
    возвращается отдельным флагом, чтобы сохранить исход сбойной операции.
    """
    if (not isinstance(operation, Operation) or not isinstance(stage, Stage) or not isinstance(code, Code)
            or (call_id is not None and not isinstance(call_id, UUID))):
        raise TypeError("Для диагностики нужны служебные значения")

    event = {
        "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "operation": operation.value,
        "stage": stage.value,
        "code": code.value,
    }
    if call_id is not None:
        event["call_id"] = str(call_id)
    payload = (json.dumps(event, separators=(",", ":")) + "\n").encode("utf-8")

    try:
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(path, flags, 0o600)
        with os.fdopen(fd, "ab") as stream:
            metadata = os.fstat(stream.fileno())
            if (not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.geteuid()
                    or metadata.st_mode & 0o077):
                return False
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            stream.write(payload)
            stream.flush()
    except OSError:
        return False
    return True
