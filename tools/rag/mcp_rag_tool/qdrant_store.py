"""Локальная коллекция Qdrant и подтверждаемая запись поисковых точек."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import batched
from math import isfinite
import re
from uuid import UUID

from .config import QdrantConfig, read_qdrant_key
from .transport import LocalHTTPError, request_json


VECTOR_SIZE = 1024
_FIELDS = ("version_id", "kind", "file")
_KINDS = frozenset(("text", "code", "image", "table", "formula"))
_COLLECTION = re.compile(r"rag_[0-9a-f]{32}_[0-9a-f]{32}")
_BATCH = 64


class QdrantError(RuntimeError):
    """Фиксированная ошибка Qdrant без запроса, ключа и тела ответа."""


@dataclass(frozen=True)
class Point:
    """Вектор и минимальные метаданные одной подготовленной поисковой части."""

    point_id: str
    version_id: str
    material_id: str
    entry_id: str
    kind: str
    file: str
    vector: Sequence[float]
    description: str | None = None

    def payload(self) -> dict[str, str]:
        """Собрать payload без локаторов, исходных байтов и прочих метаданных."""
        content = {
            "version_id": self.version_id, "material_id": self.material_id, "entry_id": self.entry_id,
            "kind": self.kind, "file": self.file,
        }
        if self.description is not None:
            content["description"] = self.description
        return content


@dataclass(frozen=True)
class Hit:
    """Одна точка результата Qdrant в порядке векторного отбора."""

    point_id: str
    payload: dict[str, str]
    score: float


def collection_name(corpus_id: str, generation_id: str) -> str:
    """Получить физическое имя коллекции из UUID одного корпуса и поколения."""
    return f"rag_{UUID(corpus_id).hex}_{UUID(generation_id).hex}"


def _collection_path(collection: str) -> str:
    """Разрешить операции только с именами физических коллекций RAG."""
    if not _COLLECTION.fullmatch(collection):
        raise QdrantError("qdrant_collection_name")
    return f"/collections/{collection}"


def _valid_uuid(value: object) -> bool:
    """Проверить, что сервер или вызывающий код передал канонический UUID."""
    try:
        return isinstance(value, str) and str(UUID(value)) == value
    except ValueError:
        return False


def _valid_payload(value: object) -> bool:
    """Проверить обязательные идентификаторы и допустимые поля записи."""
    if not isinstance(value, dict):
        return False
    return (
        set(value).issubset({"version_id", "material_id", "entry_id", "kind", "file", "description"})
        and all(_valid_uuid(value.get(key)) for key in ("version_id", "material_id", "entry_id"))
        and isinstance(value.get("kind"), str) and value["kind"] in _KINDS
        and isinstance(value.get("file"), str) and bool(value["file"])
        and ("description" not in value or isinstance(value["description"], str))
    )


def _vector(values: Sequence[float]) -> list[float]:
    """Проверить размерность и конечные значения перед передачей в Qdrant."""
    if len(values) != VECTOR_SIZE or any(
        type(value) not in (float, int) or not -3.402823466e38 <= value <= 3.402823466e38 for value in values
    ):
        raise QdrantError("qdrant_vector_shape")
    return list(values)


def _point_record(point: Point) -> dict:
    """Сформировать проверенную запись для идемпотентного upsert."""
    payload = point.payload()
    if not _valid_uuid(point.point_id) or not _valid_payload(payload):
        raise QdrantError("qdrant_point_shape")
    return {"id": point.point_id, "payload": payload, "vector": _vector(point.vector)}


class QdrantStore:
    """Набор REST-операций над физическими коллекциями одного развёртывания."""

    def __init__(self, config: QdrantConfig):
        """Запомнить путь к ключу и читать его для каждого запроса."""
        self.config = config

    def _request(
        self, method: str, path: str, deadline: float, payload: dict | None = None, *,
        allow_missing: bool = False,
    ):
        """Получить поле result проверенного ответа без переноса тела в ошибки."""
        try:
            data = request_json(
                self.config.url, method, path, deadline, payload=payload,
                headers={"api-key": read_qdrant_key(self.config.api_key_file)}, allow_not_found=allow_missing,
            )
        except LocalHTTPError as error:
            raise QdrantError(str(error)) from None
        if data is None and allow_missing:
            return None
        if not isinstance(data, dict) or data.get("status") != "ok" or "result" not in data:
            raise QdrantError("qdrant_response")
        return data["result"]

    def _complete(self, method: str, path: str, deadline: float, payload: dict) -> None:
        """Принять только завершённое изменение с wait=true."""
        result = self._request(method, path + "?wait=true", deadline, payload)
        if not isinstance(result, dict) or result.get("status") != "completed":
            raise QdrantError("qdrant_not_completed")

    def ensure_collection(self, collection: str, deadline: float) -> None:
        """Создать коллекцию и keyword-индексы либо довести прежнюю попытку до готовности.

        Существующие параметры проверяются перед записью. Ожидание создания
        каждого индекса позволяет проверять готовность при повторе команды.
        """
        path = _collection_path(collection)
        info = self._request("GET", path, deadline, allow_missing=True)
        if info is None:
            try:
                self._request("PUT", path, deadline, {
                    "vectors": {"size": VECTOR_SIZE, "distance": "Cosine", "datatype": "float32"},
                })
            except QdrantError:
                # Другой init мог создать коллекцию с тем же ID.
                if self._request("GET", path, deadline, allow_missing=True) is None:
                    raise
            info = self._request("GET", path, deadline)
        self._check_collection(info)
        for field in _FIELDS:
            if info["payload_schema"].get(field, {}).get("data_type") != "keyword":
                self._complete("PUT", path + "/index", deadline, {"field_name": field, "field_schema": "keyword"})
        self.check_collection(collection, deadline)

    def _check_collection(self, info: object) -> None:
        """Убедиться, что параметры рассчитаны на 1024 float32 и поиск cosine."""
        try:
            vectors = info["config"]["params"]["vectors"]
            schema = info["payload_schema"]
            ready = info["status"] in ("green", "yellow") and info["optimizer_status"] == "ok"
            valid = (
                ready and isinstance(schema, dict) and vectors["size"] == VECTOR_SIZE
                and vectors["distance"].casefold() == "cosine"
                and vectors.get("datatype", "float32") == "float32"
                and not info["config"]["optimizer_config"].get("prevent_unoptimized", False)
            )
        except (AttributeError, KeyError, TypeError):
            valid = False
        if not valid:
            raise QdrantError("qdrant_collection_configuration")

    def check_collection(self, collection: str, deadline: float) -> None:
        """Подтвердить параметры коллекции и наличие трёх keyword-индексов."""
        info = self._request("GET", _collection_path(collection), deadline)
        self._check_collection(info)
        if any(info["payload_schema"].get(field, {}).get("data_type") != "keyword" for field in _FIELDS):
            raise QdrantError("qdrant_payload_index")

    def upsert(self, collection: str, points: Iterable[Point], deadline: float) -> None:
        """Записать точки пакетами со стабильными ID и подтверждением применения."""
        path = _collection_path(collection) + "/points"
        for group in batched(points, _BATCH):
            self._complete("PUT", path, deadline, {"points": [_point_record(point) for point in group]})

    def verify_expected(self, collection: str, expected: dict[str, dict[str, str]], deadline: float) -> None:
        """Сверить наличие и payload каждой ожидаемой точки пакетным чтением."""
        path = _collection_path(collection) + "/points"
        if any(not _valid_uuid(point_id) or not _valid_payload(payload) for point_id, payload in expected.items()):
            raise QdrantError("qdrant_expected_point_shape")
        for group in batched(expected, _BATCH):
            result = self._request("POST", path, deadline, {
                "ids": list(group), "with_payload": True, "with_vector": False,
            })
            if not isinstance(result, list) or len(result) != len(group):
                raise QdrantError("qdrant_expected_points")
            found = {}
            for point in result:
                if not isinstance(point, dict) or not _valid_uuid(point.get("id")):
                    raise QdrantError("qdrant_expected_points")
                found[point["id"]] = point.get("payload")
            if found != {point_id: expected[point_id] for point_id in group}:
                raise QdrantError("qdrant_expected_points")

    def query(
        self, collection: str, vector: Sequence[float], version_ids: Sequence[str], limit: int, deadline: float,
        *, kind: str | None = None, file: str | None = None,
    ) -> list[Hit]:
        """Отобрать точки только активных версий, применяя оба фильтра до лимита.

        Exact включает применённые точки в сегментах, где векторный индекс
        ещё строится. Сортировку и финальный порог применяет реранкер.
        """
        path = _collection_path(collection) + "/points/query"
        if not version_ids:
            return []
        if type(limit) is not int or limit < 1 or any(not _valid_uuid(item) for item in version_ids):
            raise QdrantError("qdrant_query_shape")
        must = [{"key": "version_id", "match": {"any": list(version_ids)}}]
        for key, value in (("kind", kind), ("file", file)):
            if value is not None:
                must.append({"key": key, "match": {"value": value}})
        result = self._request("POST", path, deadline, {
            "query": _vector(vector), "filter": {"must": must}, "limit": limit,
            "params": {"exact": True, "indexed_only": False}, "with_payload": True, "with_vector": False,
        })
        points = result.get("points") if isinstance(result, dict) else None
        if not isinstance(points, list) or len(points) > limit:
            raise QdrantError("qdrant_query_response")
        hits = []
        for point in points:
            if not isinstance(point, dict):
                raise QdrantError("qdrant_query_response")
            point_id, payload, score = point.get("id"), point.get("payload"), point.get("score")
            if (not _valid_uuid(point_id) or not _valid_payload(payload)
                    or type(score) not in (float, int) or not -1.00001 <= score <= 1.00001 or not isfinite(score)):
                raise QdrantError("qdrant_query_response")
            hits.append(Hit(point_id, payload, float(score)))
        return hits

    def delete_points(self, collection: str, point_ids: Iterable[str], deadline: float) -> None:
        """Удалить только переданные UUID точек с ожиданием применения."""
        path = _collection_path(collection) + "/points/delete"
        for group in batched(point_ids, _BATCH):
            if any(not _valid_uuid(point_id) for point_id in group):
                raise QdrantError("qdrant_point_shape")
            self._complete("POST", path, deadline, {"points": list(group)})

    def delete_collection(self, collection: str, deadline: float) -> None:
        """Удалить конкретную коллекцию RAG, включая повтор после её удаления."""
        path = _collection_path(collection)
        result = self._request("DELETE", path, deadline, allow_missing=True)
        if result is not True and self._request("GET", path, deadline, allow_missing=True) is not None:
            raise QdrantError("qdrant_collection_delete")
