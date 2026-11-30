"""Блокировки и снимки исходных файлов для индексации корпуса RAG."""

from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import stat
from time import monotonic, sleep
from uuid import uuid4

import apsw

from .config import RagConfig
from .extract.material import Material
from .inference import AttestedInference, InferenceError, classify_word_image, describe_material, transcribe_formula
from .model_runtime import RuntimeErrorCode
from .qdrant_store import Point, QdrantStore
from .retrieval import response_bytes
from .sqlite_store import (
    Attempt, StoreError, assign_capture_sequence, json_text, now_utc, open_store, put_blob,
    put_expected_point, put_json_blob, put_report, start_attempt, write_transaction,
)


_LOCK_POLL = 0.025
_READ_SIZE = 256 * 1024


class SnapshotError(RuntimeError):
    """Ошибка доступа, стабильности или бюджета снимка с фиксированным кодом."""


@dataclass(frozen=True)
class Resource:
    """Связанный файл и его состояние на момент фиксации снимка."""

    file: str
    data: bytes | None
    digest: str | None

    @property
    def state(self) -> str:
        """Представить наличие файла в виде состояния для хеша и SQLite."""
        return "missing" if self.data is None else "present"


@dataclass(frozen=True)
class Snapshot:
    """Зафиксированная копия одного источника, ресурсы и монотонный номер."""

    file: str
    data: bytes
    digest: str
    resources: tuple[Resource, ...]
    sequence: int


def normalize_file(value: object) -> str:
    """Принять нормализованный относительный POSIX-путь без переходов и ссылок.

    Граница 1024 применяется к скалярным значениям Unicode. Сам путь
    дальше открывается по дескрипторам от корня с запретом ссылок.
    """
    if (not isinstance(value, str) or not value or len(value) > 1024 or "\x00" in value
            or any(part in ("", ".", "..") for part in value.split("/"))):
        raise SnapshotError("invalid_source_path")
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise SnapshotError("invalid_source_path") from None
    return value


def _remaining(deadline: float) -> float:
    """Проверить общий дедлайн до чтения или следующей попытки блокировки."""
    seconds = deadline - monotonic()
    if seconds <= 0:
        raise SnapshotError("snapshot_timeout")
    return seconds


@contextmanager
def _file_lock(path: Path, *, exclusive: bool, deadline: float) -> Iterator[None]:
    """Получить flock на стабильном inode и автоматически отпустить его при выходе.

    Блокируем закрытый обычный файл. Неблокирующий режим позволяет
    соблюдать общий дедлайн даже при длительной работе другого процесса.
    """
    _remaining(deadline)
    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        fd = os.open(path, flags, 0o600)
    except OSError:
        raise SnapshotError("snapshot_lock_unavailable") from None
    try:
        metadata = os.fstat(fd)
        if (not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.geteuid()
                or metadata.st_mode & 0o077):
            raise SnapshotError("snapshot_lock_unavailable")
        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        while True:
            _remaining(deadline)
            try:
                fcntl.flock(fd, mode | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                sleep(min(_LOCK_POLL, _remaining(deadline)))
        yield
    finally:
        os.close(fd)


@contextmanager
def maintenance_lock(state_dir: Path, *, exclusive: bool, deadline: float) -> Iterator[None]:
    """Взять общую блокировку корпуса для запросов, публикации и обслуживания.

    Только физическая очистка использует исключительный режим. У всех
    процессов один и тот же файл, который никогда не заменяется.
    """
    with _file_lock(state_dir / "maintenance.lock", exclusive=exclusive, deadline=deadline):
        yield


@contextmanager
def _parent_directory(root: Path, names: list[str]) -> Iterator[int]:
    """Обойти компоненты каталога через открытые дескрипторы без ссылок."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as descriptors:
        directory = os.open(root, flags)
        descriptors.callback(os.close, directory)
        for name in names:
            directory = os.open(name, flags, dir_fd=directory)
            descriptors.callback(os.close, directory)
        yield directory


def _file_signature(metadata: os.stat_result) -> tuple[int, int, int, int, int]:
    """Сравнить inode, размер и времена файла до и после копирования."""
    return metadata.st_dev, metadata.st_ino, metadata.st_size, metadata.st_mtime_ns, metadata.st_ctime_ns


def read_corpus_file(root: Path, file: str, max_bytes: int, deadline: float) -> bytes:
    """Скопировать обычный файл из корпуса с ограничением размера и времени.

    Дескриптор последнего компонента открывается без ссылок. После
    копирования сравниваются метаданные на том же дескрипторе и текущее
    положение файла при новом проходе по исходному пути.
    """
    components = normalize_file(file).split("/")
    directories, name = components[:-1], components[-1]
    _remaining(deadline)
    try:
        with _parent_directory(root, directories) as parent:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            with os.fdopen(fd, "rb", buffering=0) as stream:
                before = os.fstat(stream.fileno())
                if not stat.S_ISREG(before.st_mode):
                    raise SnapshotError("source_not_regular")
                if before.st_size > max_bytes:
                    raise SnapshotError("source_size")
                data = bytearray()
                while len(data) <= max_bytes:
                    _remaining(deadline)
                    chunk = stream.read(min(_READ_SIZE, max_bytes - len(data) + 1))
                    if not chunk:
                        break
                    data.extend(chunk)
                if len(data) > max_bytes:
                    raise SnapshotError("source_size")
                after = os.fstat(stream.fileno())
    except FileNotFoundError:
        raise
    except OSError:
        raise SnapshotError("source_unavailable") from None
    try:
        with _parent_directory(root, directories) as parent:
            current = os.stat(name, dir_fd=parent, follow_symlinks=False)
    except OSError:
        raise SnapshotError("source_changed") from None
    if len(data) != before.st_size or _file_signature(before) != _file_signature(after) or (
        _file_signature(after) != _file_signature(current)
    ):
        raise SnapshotError("source_changed")
    _remaining(deadline)
    return bytes(data)


def snapshot_digest(data: bytes, resources: Iterable[Resource]) -> str:
    """Хешировать версионированное представление байтов источника и ресурсов.

    Порядок обнаружения вложений не влияет на digest. Отсутствующее
    вложение имеет своё состояние и влияет на снимок даже без байтов.
    """
    record = {
        "schema_version": 1,
        "source_sha256": sha256(data).hexdigest(),
        "resources": [
            {"file": item.file, "state": item.state, "digest": item.digest}
            for item in sorted(resources, key=lambda resource: resource.file)
        ],
    }
    return sha256(json_text(record).encode("utf-8")).hexdigest()


def take_snapshot(
    config: RagConfig, connection: apsw.Connection, attempt: Attempt, file: str, deadline: float, *,
    discover: Callable[[bytes], Iterable[str]] | None = None,
) -> Snapshot:
    """Сохранить номер снимка под блокировкой источника после копирования входов.

    Отсутствующие вложения фиксируются в манифесте. Обход путей за
    пределами корпуса и изменение существующего файла прерывают снимок.
    Полный разбор и вызовы моделей выполняются после возврата.
    """
    file = normalize_file(file)
    lock_name = sha256(file.encode("utf-8")).hexdigest()
    with _file_lock(config.state_dir / f"source-{lock_name}.lock", exclusive=True, deadline=deadline):
        registered_file = connection.execute(
            "SELECT file FROM sources WHERE source_id = ?", (attempt.source_id,),
        ).get
        if registered_file != file:
            raise SnapshotError("snapshot_source_mismatch")
        try:
            source = read_corpus_file(config.source_root, file, config.limits.max_source_bytes, deadline)
        except FileNotFoundError:
            raise SnapshotError("source_missing") from None
        resources = []
        remaining_bytes = config.limits.max_unpacked_bytes
        targets = {normalize_file(target) for target in discover(source)} if discover is not None else set()
        for target in sorted(targets):
            try:
                data = read_corpus_file(config.source_root, target,
                                        min(config.limits.max_source_bytes, remaining_bytes), deadline)
            except FileNotFoundError:
                resources.append(Resource(target, None, None))
            except SnapshotError as error:
                if str(error) not in ("source_unavailable", "source_not_regular", "source_size"):
                    raise
                resources.append(Resource(target, None, None))
            else:
                remaining_bytes -= len(data)
                resources.append(Resource(target, data, sha256(data).hexdigest()))
        digest = snapshot_digest(source, resources)
        _remaining(deadline)
        sequence = assign_capture_sequence(connection, attempt)
        return Snapshot(file, source, digest, tuple(resources), sequence)


_SEARCH_CHUNK_BYTES = 3400
_REPORT_BUDGET = 128 * 1024
_WARNINGS = frozenset(("native_formula_absent",))


@dataclass(frozen=True)
class _Entry:
    """Подготовленная локальная поисковая запись до вычисления вектора."""

    point_id: str
    version_id: str
    material_id: str
    entry_id: str
    file: str
    kind: str
    text: str
    description: str | None

    def point(self, vector: list[float]) -> Point:
        """Присоединить вычисленный вектор без изменения идентификаторов SQLite."""
        return Point(self.point_id, self.version_id, self.material_id, self.entry_id, self.kind, self.file,
                     vector, self.description)


def _extract(config: RagConfig, snapshot: Snapshot, version_id: str, client: AttestedInference, deadline: float):
    """Выбрать разборщик по формату и передать только данные принятого снимка."""
    suffix = Path(snapshot.file).suffix.casefold()
    if suffix in (".txt", ".md", ".markdown"):
        from .extract.markdown import extract_markdown, extract_text

        return (extract_text(snapshot.data) if suffix == ".txt" else
                extract_markdown(snapshot.file, snapshot.data, {item.file: item.data for item in snapshot.resources}))
    if suffix == ".pdf":
        from .extract.pdf import extract_pdf

        def transcribe(data: bytes, remaining_until: float) -> str | None:
            """Перечитать только вырезку формулы через аттестованную визуальную роль."""
            try:
                return transcribe_formula(client, data, remaining_until)
            except (InferenceError, RuntimeErrorCode):
                return None

        return extract_pdf(snapshot.data, config.extract, max_pages=config.limits.max_pdf_pages, deadline=deadline,
                           transcribe=transcribe)
    if suffix in (".docx", ".doc"):
        from .extract.pdf import FormulaModels
        from .extract.word import extract_word

        formulas = FormulaModels(config.extract)

        def visual_kind(data: bytes, mime: str) -> bool:
            """Уточнить формат растрового объекта Word через проверенный описатель."""
            return classify_word_image(client, data, mime, deadline)

        def latex(data: bytes) -> str | None:
            """Использовать общий PDF-распознаватель на визуальной копии Word."""
            return formulas.recognize_bytes(data, deadline)

        return extract_word(snapshot.data, suffix=suffix, max_unpacked_bytes=config.limits.max_unpacked_bytes,
                            deadline=deadline, classify=visual_kind, recognize=latex)
    from .extract.code import extract_code, language_for

    if language_for(snapshot.file, config.extract.header_map) is None:
        raise SnapshotError("unsupported_source")
    return extract_code(snapshot.file, snapshot.data, version_id, header_map=config.extract.header_map)


def _embedding_chunks(text: str) -> Iterator[str]:
    """Разбить UTF-8 с запасом под служебные токены модели без потери символов."""
    raw = text.encode("utf-8")
    start = 0
    while start < len(raw):
        end = min(start + _SEARCH_CHUNK_BYTES, len(raw))
        if end < len(raw):
            while raw[end] & 0xC0 == 0x80:
                end -= 1
        part = raw[start:end].decode("utf-8")
        if part.strip():
            yield part
        start = end


def _search_parts(item: Material, description: str | None) -> list[tuple[str, dict]]:
    """Подготовить повторяемый текст для модели и точные части большой таблицы."""
    if item.kind == "table":
        if description is None:
            return []
        parts = []
        cells = item.facts.get("cells", ())
        for begin in range(0, len(cells), 24):
            group = [cell for cell in cells[begin:begin + 24] if cell.get("text", "").strip()]
            if not group:
                continue
            lines = [f"{cell['row_start']}:{cell['column_start']} {cell['text']}" for cell in group]
            text = description[:1300] + "\n" + "\n".join(lines)
            location = {
                "row_start": min(cell["row_start"] for cell in group), "row_end": max(cell["row_end"] for cell in group),
                "column_start": min(cell["column_start"] for cell in group),
                "column_end": max(cell["column_end"] for cell in group),
            }
            parts.extend((part, location) for part in _embedding_chunks(text))
        return parts
    if item.kind in ("formula", "image"):
        body = description
    else:
        body = item.text
        if body and item.kind == "code":
            labels = [item.code[key] for key in ("language", "symbol_kind", "scope", "symbol_name", "signature")
                      if key in item.code]
            body = " ".join(labels) + "\n" + body
    if not body or not body.strip():
        return []
    return [(part, {}) for part in _embedding_chunks(body)]


def _prepare(
    db: apsw.Connection, attempt: Attempt, snapshot: Snapshot, version: str, generation: str,
    described: list[tuple[Material, str | None, tuple[str, ...]]],
) -> tuple[list[_Entry], dict, list[dict], bool]:
    """Сохранить неизменяемые байты, материалы и ожидаемые точки одной транзакцией."""
    entries = []
    issues = []
    counts = Counter()
    complete = not any(code not in _WARNINGS for _, _, codes in described for code in codes)

    with write_transaction(db):
        source_blob = put_blob(db, snapshot.data)
        db.execute(
            """INSERT INTO versions(version_id, source_id, capture_seq, snapshot_sha256,
                 source_blob_id, created_at, complete, losses) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (version, attempt.source_id, snapshot.sequence, snapshot.digest, source_blob, now_utc(), int(complete),
             json_text([code for _, _, codes in described for code in codes])),
        )
        for resource in snapshot.resources:
            blob = put_blob(db, resource.data) if resource.data is not None else None
            db.execute("INSERT INTO snapshot_resources VALUES (?, ?, ?, ?, ?)",
                       (version, resource.file, resource.state, resource.digest, blob))
        source_metadata = {
            "id": version, "source_id": attempt.source_id, "version_id": version, "file": snapshot.file,
            "kind": "source", "representations": [], "truncated_fields": [],
        }
        db.execute("INSERT INTO version_metadata VALUES (?, ?)", (version, put_json_blob(db, source_metadata)))

        for item, description, codes in described:
            material_id = str(uuid4())
            counts[item.kind] += 1
            db.execute(
                """INSERT INTO materials(material_id, version_id, kind, location, text, description,
                   partial, code_metadata, symbol_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (material_id, version, item.kind, json_text(item.location), item.text, description,
                 int(any(code not in _WARNINGS for code in codes)), json_text(item.code) if item.code else None,
                 item.symbol_id),
            )
            representations = []
            for rep in item.representations:
                rep_id = str(uuid4())
                blob = put_blob(db, rep.data)
                db.execute("INSERT INTO representations VALUES (?, ?, ?, ?, ?)",
                           (rep_id, material_id, rep.role, rep.mime, blob))
                representations.append({"representation_id": rep_id, "role": rep.role, "mime": rep.mime,
                                        "size": len(rep.data), "sha256": sha256(rep.data).hexdigest()})
            metadata = {
                "id": material_id, "source_id": attempt.source_id, "version_id": version, "file": snapshot.file,
                "kind": item.kind, "location": item.location, "description": description,
                "representations": representations, "truncated_fields": [], **item.code,
            }
            if item.symbol_id is not None:
                metadata["symbol_id"] = item.symbol_id
            if item.kind == "formula" and item.facts.get("placement"):
                metadata["placement"] = item.facts["placement"]
            db.execute("INSERT INTO material_metadata VALUES (?, ?)", (material_id, put_json_blob(db, metadata)))
            for code in codes:
                issues.append({"code": code, "kind": item.kind, "location": item.location, "material_id": material_id,
                               "representation_ids": [rep["representation_id"] for rep in representations]})
            for number, (body, coordinates) in enumerate(_search_parts(item, description)):
                entry_id = str(uuid4())
                db.execute("INSERT INTO search_entries VALUES (?, ?, ?, ?, ?, ?)",
                           (entry_id, version, material_id, number, body, json_text(coordinates)))
                point = put_expected_point(db, generation, version, entry_id)
                entries.append(_Entry(point, version, material_id, entry_id, snapshot.file, item.kind,
                                      body, description))
        db.execute("UPDATE attempts SET status = 'prepared' WHERE attempt_id = ?", (attempt.attempt_id,))
    return entries, dict(counts), issues, complete


def _report_preview(full: dict) -> dict:
    """Отдать начальный список замечаний, измеряя с флагами и обёрткой ядра."""
    issues = full["issues"]
    low, high = 0, len(issues)
    while low < high:
        middle = (low + high + 1) // 2
        candidate = {**full, "issues": issues[:middle], "omitted_issue_count": len(issues) - middle}
        if response_bytes(candidate) <= _REPORT_BUDGET:
            low = middle
        else:
            high = middle - 1
    return {**full, "issues": issues[:low], "omitted_issue_count": len(issues) - low}


def _finish(
    db: apsw.Connection, attempt: Attempt, *, include_report: bool, status: str, published: bool,
    version_id: str | None, active_version: str | None, counts: dict, issues: list[dict],
) -> dict:
    """Зафиксировать исход попытки и, при обоих правах, полный неизменяемый отчёт."""
    db.execute("UPDATE attempts SET status = ?, published = ?, finished_at = ? WHERE attempt_id = ?",
               (status, int(published), now_utc(), attempt.attempt_id))
    base = {"status": status, "published": published}
    if include_report:
        full = {
            **base, "report_id": str(uuid4()), "source_id": attempt.source_id, "version_id": version_id,
            "active_version_id": active_version, "counts": counts, "issues": issues, "omitted_issue_count": 0,
        }
        put_report(db, attempt, full)
        return _report_preview(full)
    return base


def _source_state(db: apsw.Connection, attempt: Attempt) -> tuple:
    """Прочитать активную версию и эпоху, с которыми сравнивается решение."""
    row = db.execute(
        """SELECT s.excluded, s.exclusion_epoch, s.latest_published_seq, s.active_version_id,
           v.snapshot_sha256, v.complete FROM sources AS s LEFT JOIN versions AS v ON s.active_version_id = v.version_id
           WHERE s.source_id = ?""",
        (attempt.source_id,),
    ).fetchone()
    if row is None:
        raise StoreError("index_source_missing")
    return row


def _ready_index(db: apsw.Connection) -> tuple:
    """Найти один готовый профиль и его физическую коллекцию."""
    row = db.execute(
        """SELECT g.generation_id, g.profile_id, g.collection
           FROM corpus AS c JOIN generations AS g ON c.ready_generation_id = g.generation_id
           WHERE g.state = 'ready'""",
    ).fetchone()
    if row is None:
        raise StoreError("index_generation_missing")
    return row


def _expected_payloads(db: apsw.Connection, generation: str, version: str) -> dict[str, dict[str, str]]:
    """Восстановить точный ожидаемый набор подтверждаемых точек по SQLite."""
    rows = db.execute(
        """SELECT p.point_id, p.version_id, e.material_id, p.entry_id, m.kind, s.file, m.description
           FROM index_points AS p JOIN search_entries AS e USING(entry_id)
           JOIN materials AS m USING(material_id) JOIN versions AS v ON v.version_id = p.version_id
           JOIN sources AS s USING(source_id) WHERE p.generation_id = ? AND p.version_id = ?""",
        (generation, version),
    )
    expected = {}
    for point, version_id, material, entry, kind, file, desc in rows:
        result = {"version_id": version_id, "material_id": material, "entry_id": entry, "kind": kind, "file": file}
        if desc is not None:
            result["description"] = desc
        expected[point] = result
    return expected


def upload_entries(
    client: AttestedInference, qdrant: QdrantStore, collection: str, entries: list[_Entry], deadline: float,
) -> None:
    """Рассчитать точки под одним запуском и получить подтверждение каждой записи."""
    expected = {}
    for start in range(0, len(entries), 16):
        part = entries[start:start + 16]
        client.verify_current()
        vectors = client.embed([entry.text for entry in part], query=False, deadline=deadline)
        points = [entry.point(vector) for entry, vector in zip(part, vectors, strict=True)]
        qdrant.upsert(collection, points, deadline)
        client.verify_current()
        expected.update({point.point_id: point.payload() for point in points})
    qdrant.verify_expected(collection, expected, deadline)


def index_file(config: RagConfig, file: str, mode: str, include_report: bool, deadline: float) -> dict:
    """Индексировать версию и публиковать её после подтверждения Qdrant и того же запуска.

    Снимок фиксируется до выбора поколения. Разбор и HTTP проходят вне
    транзакций записи SQLite. Блокировка обслуживания защищает поколение
    от очистки между подготовкой точек и финальным коммитом.
    """
    file = normalize_file(file)
    with open_store(config.state_dir) as db:
        attempt = start_attempt(db, file, mode)
        with write_transaction(db):
            excluded, _, _, active, _, _ = _source_state(db, attempt)
            if excluded and mode != "publish":
                return _finish(db, attempt, include_report=include_report, status="excluded", published=False,
                               version_id=None, active_version=active, counts={}, issues=[])

        discover = None
        if Path(file).suffix.casefold() in (".md", ".markdown"):
            from .extract.markdown import discover_images

            def discover(data: bytes) -> tuple[str, ...]:
                """Обнаружить корневые пути вложений того же принятого Markdown."""
                return discover_images(file, data)

        snapshot = take_snapshot(config, db, attempt, file, deadline, discover=discover)
        with maintenance_lock(config.state_dir, exclusive=False, deadline=deadline):
            client = AttestedInference(config)
            generation, profile_id, collection = _ready_index(db)
            if client.profile.profile_id != profile_id:
                raise StoreError("embedding_profile_mismatch")
            qdrant = QdrantStore(config.qdrant)
            source = _source_state(db, attempt)
            if mode == "normal" and source[3] is not None and source[4:] == (snapshot.digest, 1):
                expected = _expected_payloads(db, generation, source[3])
                if expected:
                    qdrant.verify_expected(collection, expected, deadline)
                    with write_transaction(db):
                        client.verify_current()
                        if _source_state(db, attempt) == source and _ready_index(db)[0] == generation:
                            counts = dict(db.execute("SELECT kind, count(*) FROM materials WHERE version_id = ? GROUP BY kind",
                                                     (source[3],)))
                            return _finish(db, attempt, include_report=include_report, status="reused", published=False,
                                           version_id=source[3], active_version=source[3], counts=counts, issues=[])

            version = str(uuid4())
            materials = _extract(config, snapshot, version, client, deadline)
            if not materials:
                raise StoreError("index_empty")
            described = []
            for item in materials:
                _remaining(deadline)
                try:
                    description = describe_material(client, item, deadline)
                    described.append((item, description.text, (*item.issues, *description.issues)))
                except InferenceError:
                    described.append((item, None, (*item.issues, "description_failed")))
            entries, counts, issues, complete = _prepare(db, attempt, snapshot, version, generation, described)
            upload_entries(client, qdrant, collection, entries, deadline)
            with write_transaction(db):
                _remaining(deadline)
                client.verify_current()
                if _ready_index(db)[0] != generation:
                    raise StoreError("index_generation_changed")
                excluded, epoch, latest, active, active_digest, active_complete = _source_state(db, attempt)
                version_for_report = version
                published = False
                # Исключение отменяет старую попытку независимо от её
                # снимка. При той же эпохе уже опубликованный полный
                # снимок с теми же байтами можно вернуть даже тогда,
                # когда конкурент зафиксировал свой снимок позднее.
                if epoch != attempt.captured_epoch:
                    status = "superseded"
                elif (mode == "normal" and active is not None and active_complete and active_digest == snapshot.digest):
                    status = "reused"
                    version_for_report = active
                    counts = dict(db.execute("SELECT kind, count(*) FROM materials WHERE version_id = ? GROUP BY kind",
                                             (active,)))
                    issues = []
                elif latest >= snapshot.sequence:
                    status = "superseded"
                elif not complete or not entries:
                    status = "partial"
                    published = bool(entries and active is None and not excluded)
                else:
                    status = "published"
                    published = True
                db.execute("UPDATE versions SET state = ? WHERE version_id = ?",
                           ("published" if published else "abandoned", version))
                if published:
                    db.execute(
                        "UPDATE sources SET excluded = 0, active_version_id = ?, latest_published_seq = ? WHERE source_id = ?",
                        (version, snapshot.sequence, attempt.source_id),
                    )
                    active = version
                return _finish(db, attempt, include_report=include_report, status=status, published=published,
                               version_id=version_for_report, active_version=active, counts=counts, issues=issues)
