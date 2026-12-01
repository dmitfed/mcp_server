"""Обработчики публичного MCP-контракта офлайн RAG."""

from time import monotonic
from uuid import UUID

import apsw

from .config import ConfigurationError, load_config
from .diagnostics import Code, Operation, Stage, record_event
from .index import SnapshotError, index_file, normalize_file
from .inference import InferenceError
from .model_runtime import RuntimeErrorCode
from .qdrant_store import QdrantError
from .retrieval import DEFAULT_PART_BYTES, get_material, search_materials
from .sqlite_store import StoreError, open_store


_ROLE_FAILURES = {
    "embedding": (Stage.EMBEDDING, Code.EMBEDDING_FAILED),
    "reranker": (Stage.RERANKING, Code.RERANKING_FAILED),
    "describe": (Stage.DESCRIPTION, Code.DESCRIPTION_FAILED),
}


def _record_failure(config, operation: Operation, error: Exception) -> None:
    """Преобразовать ошибку в фиксированный код, исключив пользовательские данные."""
    if isinstance(error, QdrantError):
        stage, code = Stage.QDRANT, Code.QDRANT_FAILED
    elif isinstance(error, RuntimeErrorCode):
        # Процесс конкретной роли может исчезнуть при действующей записи
        # аттестации. Отдельно указываем, на каком этапе остановился вызов.
        stage, code = _ROLE_FAILURES.get(error.role, (Stage.PROFILE, Code.RUNTIME_CHANGED))
    elif isinstance(error, InferenceError):
        if operation == Operation.SEARCH:
            stage, code = Stage.RERANKING, Code.RERANKING_FAILED
        else:
            stage, code = Stage.EMBEDDING, Code.EMBEDDING_FAILED
    elif isinstance(error, (apsw.Error, StoreError)):
        stage, code = Stage.SQLITE, Code.SQLITE_FAILED
    elif isinstance(error, SnapshotError):
        stage, code = Stage.SNAPSHOT, Code.SOURCE_UNAVAILABLE
    else:
        stage, code = Stage.EXTRACTION, Code.EXTRACTION_FAILED
    record_event(config.diagnostics_path, operation, stage, code)


def rag_index(arguments: dict, context) -> dict:
    """Проиндексировать указанный файл после проверки права rag.index."""
    if "rag.index" not in context.grants:
        raise PermissionError("rag.index")
    file = normalize_file(arguments["file"])
    config = load_config()
    try:
        return index_file(config, file, arguments.get("mode", "normal"), "rag.read" in context.grants,
                          monotonic() + config.limits.index_timeout_seconds)
    except (ValueError, RuntimeError, apsw.Error, OSError) as error:
        _record_failure(config, Operation.INDEX, error)
        raise


def rag_get(arguments: dict, context) -> dict:
    """Прочитать материал, исходную версию или отчёт после проверки права rag.read."""
    if "rag.read" not in context.grants:
        raise PermissionError("rag.read")
    config = load_config()
    identity = str(UUID(arguments["id"]))
    representation = arguments.get("representation_id")
    deadline = monotonic() + config.limits.get_timeout_seconds
    try:
        with open_store(config.state_dir, readonly=True) as connection:
            result = get_material(
                connection, identity, view=arguments.get("view", "metadata"), representation_id=representation,
                offset=arguments.get("offset", 0), length=arguments.get("length", DEFAULT_PART_BYTES),
            )
        if monotonic() >= deadline:
            raise StoreError("get_timeout")
        return result
    except (ValueError, RuntimeError, apsw.Error, OSError) as error:
        _record_failure(config, Operation.GET, error)
        raise


def rag_search(arguments: dict, context) -> dict:
    """Найти материал и применить обязательный реранкинг после проверки права rag.read."""
    if "rag.read" not in context.grants:
        raise PermissionError("rag.read")
    query = arguments["query"]
    if not query.strip() or "\x00" in query:
        raise ValueError("search_query_invalid")
    query.encode("utf-8")
    file = normalize_file(arguments["file"]) if "file" in arguments else None
    config = load_config()
    try:
        return search_materials(
            config, query, arguments.get("limit", 5), monotonic() + config.limits.search_timeout_seconds,
            kind=arguments.get("kind"), file=file, threshold=arguments.get("min_score", config.limits.default_min_score),
        )
    except (ValueError, RuntimeError, apsw.Error, OSError) as error:
        _record_failure(config, Operation.SEARCH, error)
        raise
