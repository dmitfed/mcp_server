"""Чтение неизменяемой версии, материала и отчёта напрямую из SQLite."""

from base64 import b64encode
import json
import mimetypes
from time import monotonic

import apsw

from .sqlite_store import StoreError, read_blob


DEFAULT_PART_BYTES = 64 * 1024
MAX_PART_BYTES = 128 * 1024
MAX_METADATA_BYTES = 128 * 1024


def response_bytes(value: dict) -> int:
    """Измерить внутреннее сообщение ядра с точным ASCII-экранированием."""
    return len(json.dumps({"result": value}, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode())


def fit_metadata(metadata: dict, limit: int = MAX_METADATA_BYTES) -> dict:
    """Сохранить ключи идентификации и уместившиеся поля с отметками сокращения."""
    view = dict(metadata)
    view["truncated_fields"] = []
    if response_bytes(view) <= limit:
        return view
    truncation: list[str] = view["truncated_fields"]
    for field in ("description", "signature", "scope", "symbol_name"):
        if field in view and response_bytes(view) > limit:
            view.pop(field)
            truncation.append(field)
    if response_bytes(view) > limit and "representations" in view:
        items = view["representations"]
        truncation.append("representations")
        low, high = 0, len(items)
        while low < high:
            middle = (low + high + 1) // 2
            view["representations"] = items[:middle]
            if response_bytes(view) <= limit:
                low = middle
            else:
                high = middle - 1
        view["representations"] = items[:low]
    if response_bytes(view) > limit:
        for field in tuple(view):
            if (field not in ("id", "source_id", "version_id", "file", "kind", "location", "symbol_id", "truncated_fields")
                    and response_bytes(view) > limit):
                view.pop(field)
                if field not in truncation:
                    truncation.append(field)
    if response_bytes(view) > limit:
        raise StoreError("metadata_budget")
    return view


def _metadata_blob(connection: apsw.Connection, identity: str) -> int | None:
    """Найти сохранённые полные метаданные материала или исходной версии."""
    result = connection.execute(
        "SELECT blob_id FROM material_metadata WHERE material_id = ?"
        " UNION ALL SELECT blob_id FROM version_metadata WHERE version_id = ?",
        (identity, identity),
    ).fetchall()
    if not result:
        return None
    if len(result) != 1:
        raise StoreError("metadata_identity_collision")
    return result[0][0]


def _content_blob(connection: apsw.Connection, identity: str, representation: str | None) -> tuple[int, str] | None:
    """Получить только то представление, которое относится к запрошенному ID."""
    if representation is not None:
        return connection.execute(
            "SELECT blob_id, mime FROM representations WHERE material_id = ? AND representation_id = ?",
            (identity, representation),
        ).fetchone()
    row = connection.execute(
        "SELECT v.source_blob_id, s.file FROM versions AS v JOIN sources AS s USING(source_id) WHERE v.version_id = ?",
        (identity,),
    ).fetchone()
    if row is None:
        return None
    blob, file = row
    return blob, mimetypes.guess_type(file)[0] or "application/octet-stream"


def get_material(
    connection: apsw.Connection, identity: str, *, view: str = "metadata", representation_id: str | None = None,
    offset: int = 0, length: int = DEFAULT_PART_BYTES,
) -> dict:
    """Прочитать метаданные или одну часть по ID в согласованном снимке SQLite.

    Представление материала требует пары ID, представление версии — только
    ID самой версии. Полные метаданные и отчёт возвращаются сырыми байтами
    по диапазону, поэтому граница части может делить символ UTF-8.
    """
    if type(length) is not int or not 1 <= length <= MAX_PART_BYTES or type(offset) is not int or offset < 0:
        raise StoreError("get_range")
    if representation_id is not None and view != "content":
        raise StoreError("get_representation")
    with connection:
        if view in ("metadata", "full_metadata"):
            blob = _metadata_blob(connection, identity)
            if blob is None:
                raise StoreError("get_identity")
            if view == "metadata":
                if offset != 0 or length != DEFAULT_PART_BYTES:
                    raise StoreError("get_range")
                total = connection.execute("SELECT size FROM blobs WHERE blob_id = ?", (blob,)).get
                try:
                    raw = read_blob(connection, blob, 0, total).data
                    return fit_metadata(json.loads(raw))
                except (TypeError, ValueError, UnicodeError):
                    raise StoreError("metadata_integrity") from None
            mime = "application/json"
        elif view == "report":
            blob = connection.execute("SELECT blob_id FROM reports WHERE report_id = ?", (identity,)).get
            mime = "application/json"
            if blob is None:
                raise StoreError("get_identity")
        elif view == "content":
            result = _content_blob(connection, identity, representation_id)
            if result is None:
                raise StoreError("get_identity")
            blob, mime = result
        else:
            raise StoreError("get_view")

        try:
            part = read_blob(connection, blob, offset, length)
        except ValueError:
            raise StoreError("get_range") from None
        return {
            "id": identity, "mime": mime, "size": part.total_bytes, "sha256": part.sha256, "offset": offset,
            "length": len(part.data), "next_offset": part.next_offset, "data_base64": b64encode(part.data).decode("ascii"),
        }


_MAX_HIT_BYTES = 40 * 1024
_MAX_LOCATION_BYTES = 4 * 1024
_MAX_MCP_BYTES = 1024 * 1024


def _fit_hit(hit: dict) -> dict:
    """Уместить предпросмотр результата с неизменными обязательными полями."""
    location = json.dumps(hit["location"], ensure_ascii=True, separators=(",", ":")).encode()
    if len(location) > _MAX_LOCATION_BYTES:
        raise StoreError("location_budget")
    result = dict(hit)
    result["truncated_fields"] = []
    result["excerpt_truncated"] = len(result["excerpt"]) > 2000
    if result["excerpt_truncated"]:
        result["excerpt"] = result["excerpt"][:2000]
        result["truncated_fields"].append("excerpt")
    for key in ("signature", "scope", "symbol_name", "language", "symbol_kind", "excerpt"):
        if response_bytes(result) <= _MAX_HIT_BYTES:
            break
        value = result.get(key)
        if not isinstance(value, str):
            continue
        if key not in result["truncated_fields"]:
            result["truncated_fields"].append(key)
        if key == "excerpt":
            result["excerpt_truncated"] = True
        low, high = 0, len(value)
        while low < high:
            middle = (low + high + 1) // 2
            result[key] = value[:middle]
            if response_bytes(result) <= _MAX_HIT_BYTES:
                low = middle
            else:
                high = middle - 1
        result[key] = value[:low]
    if response_bytes(result) > _MAX_HIT_BYTES:
        raise StoreError("search_hit_budget")
    return result


def _load_hits(connection, hits, generation: str, active: set[str]) -> list[tuple[dict, str]]:
    """Проверить векторные идентификаторы и восстановить неизменяемые данные SQLite."""
    ordered = []
    seen = set()
    for hit in hits:
        row = connection.execute(
            """SELECT p.version_id, p.entry_id, e.text, e.location, m.material_id, m.kind, m.location,
                      m.text, m.description, m.code_metadata, m.symbol_id, s.source_id, s.file
               FROM index_points AS p JOIN search_entries AS e USING(entry_id)
               JOIN materials AS m USING(material_id) JOIN versions AS v ON v.version_id = p.version_id
               JOIN sources AS s USING(source_id) WHERE p.generation_id = ? AND p.point_id = ?""",
            (generation, hit.point_id),
        ).fetchone()
        if row is None or hit.point_id in seen:
            raise StoreError("search_point_integrity")
        seen.add(hit.point_id)
        version, entry, text, part_loc, material, kind, locator, raw, desc, metadata, symbol, source, file = row
        payload = {"version_id": version, "entry_id": entry, "material_id": material, "kind": kind, "file": file}
        if desc is not None:
            payload["description"] = desc
        if version not in active or payload != hit.payload:
            raise StoreError("search_point_integrity")
        code = json.loads(metadata) if metadata is not None else {}
        excerpt = text if kind == "table" else desc or raw or text
        result = {"id": material, "source_id": source, "version_id": version, "file": file,
                  "kind": kind, "location": json.loads(locator), "excerpt": excerpt}
        for key in ("language", "symbol_kind", "symbol_name", "scope", "signature"):
            if key in code:
                result[key] = code[key]
        if symbol is not None:
            result["symbol_id"] = symbol
        if kind == "table" and (table_part := json.loads(part_loc)):
            result["table_part"] = table_part
        ordered.append((result, text))
    return ordered


def search_materials(
    config, query: str, limit: int, deadline: float, *, kind: str | None = None, file: str | None = None,
    threshold: float, trace: dict | None = None,
) -> dict:
    """Найти кандидатов в одном снимке и реранжировать весь непустой пул.

    Блокировка обслуживания покрывает чтение поколения и выборку Qdrant.
    Реранкер получает неизменяемый текст уже проверенных записей.
    Локальная приёмка может запросить длительность этапов и оценки без
    добавления служебных полей в ответ MCP.
    """
    from .index import maintenance_lock
    from .inference import AttestedInference
    from .qdrant_store import QdrantStore
    from .sqlite_store import open_store

    client = AttestedInference(config)
    qdrant = QdrantStore(config.qdrant)
    with (maintenance_lock(config.state_dir, exclusive=False, deadline=deadline),
          open_store(config.state_dir, readonly=True) as connection, connection):
        row = connection.execute(
            """SELECT g.generation_id, g.profile_id, g.collection FROM corpus AS c
               JOIN generations AS g ON g.generation_id = c.ready_generation_id WHERE g.state = 'ready'"""
        ).fetchone()
        if row is None or row[1] != client.profile.profile_id:
            raise StoreError("search_profile_incompatible")
        generation, _, collection = row
        active = [record[0] for record in connection.execute(
            """SELECT active_version_id FROM sources
               WHERE excluded = 0 AND active_version_id IS NOT NULL AND (? IS NULL OR file = ?)""",
            (file, file),
        )]
        if not active:
            qdrant.check_collection(collection, deadline)
            return {"matches": []}
        vector_started = monotonic()
        (vector,) = client.embed([query], query=True, deadline=deadline)
        hits = qdrant.query(collection, vector, active, config.limits.pool_limit, deadline, kind=kind, file=file)
        candidates = _load_hits(connection, hits, generation, set(active))
        if trace is not None:
            trace["vector_seconds"] = monotonic() - vector_started
    if not candidates:
        return {"matches": []}

    rerank_started = monotonic()
    scores = client.rerank(query, [text for _, text in candidates], deadline)
    if trace is not None:
        trace["rerank_seconds"] = monotonic() - rerank_started
        trace["candidates"] = [
            {"id": hit["id"], "version_id": hit["version_id"], "file": hit["file"], "kind": hit["kind"],
             "location": hit["location"], "scope": hit.get("scope"), "symbol_name": hit.get("symbol_name"),
             "symbol_kind": hit.get("symbol_kind"),
             "point_id": vector_hit.point_id, "vector_score": vector_hit.score, "rerank_score": score}
            for (hit, _), vector_hit, score in zip(candidates, hits, scores, strict=True)
        ]
    return _ranked_response(candidates, scores, threshold, limit)


def _ranked_response(candidates: list[tuple[dict, str]], scores: list[float], threshold: float, limit: int) -> dict:
    """Сохранить лучшую часть материала и исходный порядок при равной оценке."""
    ordered = sorted(zip(candidates, scores, strict=True), key=lambda item: -item[1])
    unique = set()
    matches = []
    for (candidate, _), score in ordered:
        material_id = candidate["id"]
        if score < threshold or material_id in unique:
            continue
        unique.add(material_id)
        matches.append(_fit_hit({**candidate, "score": score}))
        if len(matches) == limit:
            break
    response = {"matches": matches}
    if response_bytes(response) > _MAX_MCP_BYTES:
        raise StoreError("search_response_budget")
    return response
