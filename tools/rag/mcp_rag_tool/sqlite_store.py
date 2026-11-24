"""Локальное SQLite-хранилище корпуса, материалов и состояния векторного индекса."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from uuid import UUID, uuid4, uuid5

import apsw


DATABASE_NAME = "rag.sqlite3"
SCHEMA_VERSION = 1
_BUSY_TIMEOUT_MS = 1000


class StoreError(RuntimeError):
    """Нарушение инварианта локального корпуса с фиксированным кодом."""


def _uuid_column(name: str) -> str:
    """Определить SQL-проверку строчной канонической записи UUID."""
    return f"""TEXT CHECK(
        length({name}) = 36
        AND substr({name}, 9, 1) = '-' AND substr({name}, 14, 1) = '-'
        AND substr({name}, 19, 1) = '-' AND substr({name}, 24, 1) = '-'
        AND length(replace({name}, '-', '')) = 32
        AND replace({name}, '-', '') NOT GLOB '*[^0-9a-f]*'
    )"""


def _digest_column(name: str) -> str:
    """Определить SQL-проверку SHA-256 в виде 64 строчных цифр hex."""
    return f"TEXT CHECK(length({name}) = 64 AND {name} NOT GLOB '*[^0-9a-f]*')"


_SCHEMA = f"""
CREATE TABLE blobs (
    blob_id INTEGER PRIMARY KEY,
    sha256 {_digest_column("sha256")} NOT NULL,
    size INTEGER NOT NULL CHECK(size >= 0),
    data BLOB NOT NULL CHECK(length(data) = size),
    UNIQUE(sha256, size),
    UNIQUE(blob_id, sha256)
) STRICT;

CREATE TABLE corpus (
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
    corpus_id {_uuid_column("corpus_id")} NOT NULL UNIQUE,
    catalog_revision INTEGER NOT NULL DEFAULT 0 CHECK(catalog_revision >= 0),
    ready_generation_id TEXT,
    FOREIGN KEY(corpus_id, ready_generation_id) REFERENCES generations(corpus_id, generation_id)
) STRICT;

CREATE TABLE sources (
    source_id {_uuid_column("source_id")} PRIMARY KEY,
    corpus_id TEXT NOT NULL REFERENCES corpus(corpus_id),
    file TEXT NOT NULL CHECK(length(file) BETWEEN 1 AND 1024 AND substr(file, 1, 1) <> '/'
        AND instr('/' || file || '/', '//') = 0 AND instr('/' || file || '/', '/./') = 0
        AND instr('/' || file || '/', '/../') = 0 AND instr(file, char(0)) = 0),
    excluded INTEGER NOT NULL DEFAULT 0 CHECK(excluded IN (0, 1)),
    exclusion_epoch INTEGER NOT NULL DEFAULT 0 CHECK(exclusion_epoch >= 0),
    capture_clock INTEGER NOT NULL DEFAULT 0 CHECK(capture_clock >= 0),
    latest_published_seq INTEGER NOT NULL DEFAULT 0 CHECK(latest_published_seq BETWEEN 0 AND capture_clock),
    active_version_id TEXT,
    CHECK(excluded = 0 OR active_version_id IS NULL),
    UNIQUE(corpus_id, file),
    FOREIGN KEY(source_id, active_version_id) REFERENCES versions(source_id, version_id)
) STRICT;

CREATE TABLE attempts (
    attempt_id {_uuid_column("attempt_id")} PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources,
    captured_epoch INTEGER NOT NULL CHECK(captured_epoch >= 0),
    capture_seq INTEGER CHECK(capture_seq > 0),
    mode TEXT NOT NULL CHECK(mode IN ('normal', 'refresh', 'publish')),
    status TEXT NOT NULL DEFAULT 'started' CHECK(status IN
        ('started', 'prepared', 'published', 'reused', 'partial', 'superseded', 'excluded', 'failed')),
    published INTEGER NOT NULL DEFAULT 0 CHECK(published IN (0, 1)),
    started_at TEXT NOT NULL,
    finished_at TEXT,
    CHECK((status = 'published' AND published = 1) OR status = 'partial'
        OR (status <> 'published' AND published = 0)),
    UNIQUE(source_id, attempt_id),
    UNIQUE(source_id, capture_seq)
) STRICT;

CREATE TABLE versions (
    version_id {_uuid_column("version_id")} PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources,
    capture_seq INTEGER NOT NULL,
    snapshot_sha256 {_digest_column("snapshot_sha256")} NOT NULL,
    source_blob_id INTEGER NOT NULL REFERENCES blobs,
    created_at TEXT NOT NULL,
    complete INTEGER NOT NULL CHECK(complete IN (0, 1)),
    losses TEXT NOT NULL CHECK(json_valid(losses, 1) AND json_type(losses) = 'array'),
    state TEXT NOT NULL DEFAULT 'prepared' CHECK(state IN ('prepared', 'published', 'abandoned')),
    UNIQUE(source_id, version_id),
    UNIQUE(source_id, capture_seq),
    FOREIGN KEY(source_id, capture_seq) REFERENCES attempts(source_id, capture_seq)
) STRICT;

CREATE TABLE snapshot_resources (
    version_id TEXT NOT NULL REFERENCES versions,
    file TEXT NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('present', 'missing')),
    digest TEXT,
    blob_id INTEGER,
    CHECK((state = 'present' AND digest IS NOT NULL AND blob_id IS NOT NULL)
        OR (state = 'missing' AND digest IS NULL AND blob_id IS NULL)),
    PRIMARY KEY(version_id, file),
    FOREIGN KEY(blob_id, digest) REFERENCES blobs(blob_id, sha256)
) STRICT;

CREATE TABLE materials (
    material_id {_uuid_column("material_id")} PRIMARY KEY,
    version_id TEXT NOT NULL REFERENCES versions,
    kind TEXT NOT NULL CHECK(kind IN ('text', 'code', 'image', 'table', 'formula')),
    location TEXT NOT NULL CHECK(json_valid(location, 1) AND json_type(location) = 'object'),
    text TEXT,
    description TEXT CHECK(description IS NULL OR length(trim(description)) > 0),
    partial INTEGER NOT NULL DEFAULT 0 CHECK(partial IN (0, 1)),
    code_metadata TEXT CHECK(code_metadata IS NULL OR (kind = 'code'
        AND json_valid(code_metadata, 1) AND json_type(code_metadata) = 'object')),
    symbol_id {_uuid_column("symbol_id")} CHECK(symbol_id IS NULL OR kind = 'code'),
    UNIQUE(version_id, material_id)
) STRICT;

CREATE TABLE representations (
    representation_id {_uuid_column("representation_id")} PRIMARY KEY,
    material_id TEXT NOT NULL REFERENCES materials,
    role TEXT NOT NULL CHECK(role IN ('original', 'preview', 'structured', 'text')),
    mime TEXT NOT NULL CHECK(instr(mime, '/') > 1),
    blob_id INTEGER NOT NULL REFERENCES blobs
) STRICT;

CREATE TABLE material_metadata (
    material_id TEXT PRIMARY KEY REFERENCES materials,
    blob_id INTEGER NOT NULL REFERENCES blobs
) STRICT;

CREATE TABLE version_metadata (
    version_id TEXT PRIMARY KEY REFERENCES versions,
    blob_id INTEGER NOT NULL REFERENCES blobs
) STRICT;

CREATE TABLE reports (
    report_id {_uuid_column("report_id")} PRIMARY KEY,
    attempt_id TEXT NOT NULL UNIQUE,
    source_id TEXT NOT NULL,
    version_id TEXT,
    blob_id INTEGER NOT NULL REFERENCES blobs,
    FOREIGN KEY(source_id, attempt_id) REFERENCES attempts(source_id, attempt_id),
    FOREIGN KEY(source_id, version_id) REFERENCES versions(source_id, version_id)
) STRICT;

CREATE TABLE search_entries (
    entry_id {_uuid_column("entry_id")} PRIMARY KEY,
    version_id TEXT NOT NULL,
    material_id TEXT NOT NULL,
    part_number INTEGER NOT NULL CHECK(part_number >= 0),
    text TEXT NOT NULL CHECK(length(trim(text)) > 0),
    location TEXT NOT NULL CHECK(json_valid(location, 1) AND json_type(location) = 'object'),
    UNIQUE(material_id, part_number),
    UNIQUE(version_id, entry_id),
    FOREIGN KEY(version_id, material_id) REFERENCES materials(version_id, material_id)
) STRICT;

CREATE TABLE embedding_profiles (
    profile_id {_digest_column("profile_id")} PRIMARY KEY,
    canonical_json TEXT NOT NULL CHECK(json_valid(canonical_json, 1) AND json_type(canonical_json) = 'object'),
    references_json TEXT NOT NULL CHECK(json_valid(references_json, 1) AND json_type(references_json) = 'object')
) STRICT;

CREATE TABLE generations (
    generation_id {_uuid_column("generation_id")} PRIMARY KEY,
    corpus_id TEXT NOT NULL REFERENCES corpus(corpus_id),
    profile_id TEXT NOT NULL REFERENCES embedding_profiles,
    collection TEXT NOT NULL UNIQUE,
    state TEXT NOT NULL CHECK(state IN ('building', 'ready', 'retired')),
    source_revision INTEGER NOT NULL CHECK(source_revision >= 0),
    UNIQUE(corpus_id, generation_id)
) STRICT;

CREATE TABLE index_points (
    generation_id TEXT NOT NULL REFERENCES generations,
    version_id TEXT NOT NULL,
    entry_id TEXT NOT NULL,
    point_id {_uuid_column("point_id")} NOT NULL UNIQUE,
    PRIMARY KEY(generation_id, entry_id),
    FOREIGN KEY(version_id, entry_id) REFERENCES search_entries(version_id, entry_id)
) STRICT;

CREATE INDEX active_versions ON sources(active_version_id) WHERE active_version_id IS NOT NULL;
CREATE INDEX materials_by_version ON materials(version_id);
CREATE INDEX representations_by_material ON representations(material_id);
CREATE INDEX index_points_by_version ON index_points(generation_id, version_id);

-- Материалы и ссылки на их байты неизменяемы после вставки.
CREATE TRIGGER immutable_blobs BEFORE UPDATE ON blobs
BEGIN SELECT RAISE(ABORT, 'immutable blob'); END;
CREATE TRIGGER immutable_resources BEFORE UPDATE ON snapshot_resources
BEGIN SELECT RAISE(ABORT, 'immutable snapshot resource'); END;
CREATE TRIGGER immutable_materials BEFORE UPDATE ON materials
BEGIN SELECT RAISE(ABORT, 'immutable material'); END;
CREATE TRIGGER immutable_representations BEFORE UPDATE ON representations
BEGIN SELECT RAISE(ABORT, 'immutable representation'); END;
CREATE TRIGGER immutable_material_metadata BEFORE UPDATE ON material_metadata
BEGIN SELECT RAISE(ABORT, 'immutable material metadata'); END;
CREATE TRIGGER immutable_version_metadata BEFORE UPDATE ON version_metadata
BEGIN SELECT RAISE(ABORT, 'immutable version metadata'); END;
CREATE TRIGGER immutable_reports BEFORE UPDATE ON reports
BEGIN SELECT RAISE(ABORT, 'immutable report'); END;
CREATE TRIGGER immutable_search_entries BEFORE UPDATE ON search_entries
BEGIN SELECT RAISE(ABORT, 'immutable search entry'); END;
CREATE TRIGGER immutable_profiles BEFORE UPDATE ON embedding_profiles
BEGIN SELECT RAISE(ABORT, 'immutable profile'); END;
CREATE TRIGGER immutable_versions BEFORE UPDATE OF version_id, source_id, capture_seq, snapshot_sha256,
    source_blob_id, created_at, complete, losses ON versions
BEGIN SELECT RAISE(ABORT, 'immutable version content'); END;

-- Указатель корпуса ссылается на готовое поколение того же корпуса.
CREATE TRIGGER ready_generation_update BEFORE UPDATE OF ready_generation_id ON corpus
WHEN NEW.ready_generation_id IS NOT NULL AND NOT EXISTS (
    SELECT 1 FROM generations WHERE generation_id = NEW.ready_generation_id AND state = 'ready'
)
BEGIN SELECT RAISE(ABORT, 'generation is not ready'); END;
CREATE TRIGGER active_generation_retire BEFORE UPDATE OF state ON generations
WHEN NEW.state <> 'ready' AND EXISTS (SELECT 1 FROM corpus WHERE ready_generation_id = OLD.generation_id)
BEGIN SELECT RAISE(ABORT, 'generation is active'); END;

-- Эпоха и порядок снимков принадлежат источнику. У старого снимка
-- нет возможности уменьшить счётчики или перевести указатель назад.
CREATE TRIGGER source_clock BEFORE UPDATE ON sources
WHEN NEW.capture_clock < OLD.capture_clock OR NEW.exclusion_epoch < OLD.exclusion_epoch
    OR NEW.latest_published_seq < OLD.latest_published_seq
BEGIN SELECT RAISE(ABORT, 'source clock moved backwards'); END;
CREATE TRIGGER attempt_capture BEFORE UPDATE OF capture_seq ON attempts
WHEN OLD.capture_seq IS NOT NULL OR NEW.capture_seq IS NULL
    OR NEW.capture_seq <> (SELECT capture_clock FROM sources WHERE source_id = NEW.source_id)
BEGIN SELECT RAISE(ABORT, 'invalid capture sequence'); END;
CREATE TRIGGER active_version_update BEFORE UPDATE OF active_version_id, latest_published_seq ON sources
WHEN NEW.active_version_id IS NOT NULL AND NOT EXISTS (
    SELECT 1 FROM versions
    WHERE version_id = NEW.active_version_id AND source_id = NEW.source_id
      AND capture_seq = NEW.latest_published_seq AND state = 'published'
)
BEGIN SELECT RAISE(ABORT, 'invalid active version'); END;
CREATE TRIGGER active_version_transition BEFORE UPDATE OF state ON versions
WHEN NEW.state <> 'published' AND EXISTS (SELECT 1 FROM sources WHERE active_version_id = OLD.version_id)
BEGIN SELECT RAISE(ABORT, 'version is active'); END;
CREATE TRIGGER catalog_revision_update AFTER UPDATE OF active_version_id, exclusion_epoch ON sources
WHEN NEW.active_version_id IS NOT OLD.active_version_id OR NEW.exclusion_epoch <> OLD.exclusion_epoch
BEGIN UPDATE corpus SET catalog_revision = catalog_revision + 1 WHERE corpus_id = NEW.corpus_id; END;

-- В Qdrant ищутся объекты, у которых подготовлено текстовое описание.
CREATE TRIGGER search_object_description BEFORE INSERT ON search_entries
WHEN EXISTS (
    SELECT 1 FROM materials WHERE material_id = NEW.material_id
      AND kind IN ('image', 'table', 'formula') AND description IS NULL
)
BEGIN SELECT RAISE(ABORT, 'missing object description'); END;
"""


@dataclass(frozen=True)
class BlobSlice:
    """Данные одной части вместе с контрольной суммой и размером всего BLOB."""

    data: bytes
    sha256: str
    total_bytes: int
    offset: int

    @property
    def next_offset(self) -> int | None:
        """Отдать позицию продолжения, если в BLOB остались байты."""
        end = self.offset + len(self.data)
        return end if end < self.total_bytes else None


@dataclass(frozen=True)
class Attempt:
    """Начатый импорт и зафиксированная эпоха исключения источника."""

    attempt_id: str
    source_id: str
    captured_epoch: int


def now_utc() -> str:
    """Получить отметку UTC с точностью до микросекунд для записи состояния."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def json_text(value: object) -> str:
    """Представить JSON компактной строкой с прямым Unicode и конечными числами."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


@contextmanager
def write_transaction(connection: apsw.Connection) -> Iterator[None]:
    """Взять блокировку SQLite до первой записи и откатить незавершённую работу.

    Такой режим делает сравнение состояния и запись исхода одной
    транзакцией. При ошибке коммита также освобождаем транзакцию.
    """
    connection.execute("BEGIN IMMEDIATE")
    try:
        yield
        connection.execute("COMMIT")
    except BaseException:
        if not connection.get_autocommit():
            connection.execute("ROLLBACK")
        raise


@contextmanager
def open_store(
    state_dir: Path, *, create: bool = False, readonly: bool = False, busy_timeout_ms: int = _BUSY_TIMEOUT_MS,
) -> Iterator[apsw.Connection]:
    """Открыть один локальный корпус со включёнными внешними ключами и WAL.

    Только инициализация включает создание файла и схемы. Обычное
    чтение и операции записи требуют уже созданной схемы нужной версии.
    """
    if create and readonly:
        raise ValueError("Нельзя создать хранилище в режиме чтения")
    if type(busy_timeout_ms) is not int or not 0 <= busy_timeout_ms <= _BUSY_TIMEOUT_MS:
        raise ValueError("Недопустимый таймаут блокировки SQLite")
    flags = apsw.SQLITE_OPEN_READONLY if readonly else apsw.SQLITE_OPEN_READWRITE
    if create:
        flags |= apsw.SQLITE_OPEN_CREATE
    connection = apsw.Connection(str(state_dir / DATABASE_NAME), flags=flags | apsw.SQLITE_OPEN_NOFOLLOW)
    try:
        connection.set_busy_timeout(busy_timeout_ms)
        connection.pragma("foreign_keys", True)
        connection.pragma("synchronous", "FULL")
        journal = connection.pragma("journal_mode", "WAL") if create else connection.pragma("journal_mode")
        if journal != "wal":
            raise StoreError("sqlite_wal_unavailable")
        if create:
            with write_transaction(connection):
                if connection.pragma("user_version") == 0:
                    connection.execute(_SCHEMA)
                    connection.pragma("user_version", SCHEMA_VERSION)
        if connection.pragma("user_version") != SCHEMA_VERSION:
            raise StoreError("sqlite_schema_version")
        yield connection
    finally:
        connection.close()


def start_attempt(connection: apsw.Connection, file: str, mode: str) -> Attempt:
    """Найти источник и сохранить текущую эпоху до чтения файлов снимка."""
    with write_transaction(connection):
        corpus_id = connection.execute("SELECT corpus_id FROM corpus").get
        if corpus_id is None:
            raise StoreError("corpus_uninitialized")
        connection.execute(
            "INSERT INTO sources(source_id, corpus_id, file) VALUES (?, ?, ?) ON CONFLICT(corpus_id, file) DO NOTHING",
            (str(uuid4()), corpus_id, file),
        )
        source_id, epoch = connection.execute(
            "SELECT source_id, exclusion_epoch FROM sources WHERE corpus_id = ? AND file = ?", (corpus_id, file),
        ).get
        attempt = Attempt(str(uuid4()), source_id, epoch)
        connection.execute(
            "INSERT INTO attempts(attempt_id, source_id, captured_epoch, mode, started_at) VALUES (?, ?, ?, ?, ?)",
            (attempt.attempt_id, attempt.source_id, attempt.captured_epoch, mode, now_utc()),
        )
    return attempt


def assign_capture_sequence(connection: apsw.Connection, attempt: Attempt) -> int:
    """Зафиксировать следующий порядковый номер под короткой блокировкой источника.

    При повторной операции над той же попыткой возвращается сохранённый
    номер. Вызов выполняется внутри блокировки фиксации снимка T015.
    """
    with write_transaction(connection):
        row = connection.execute(
            "SELECT capture_seq FROM attempts WHERE attempt_id = ? AND source_id = ?",
            (attempt.attempt_id, attempt.source_id),
        ).fetchone()
        if row is None:
            raise StoreError("attempt_missing")
        if row[0] is not None:
            return row[0]
        sequence = connection.execute(
            "UPDATE sources SET capture_clock = capture_clock + 1 WHERE source_id = ? RETURNING capture_clock",
            (attempt.source_id,),
        ).get
        connection.execute(
            "UPDATE attempts SET capture_seq = ? WHERE attempt_id = ?", (sequence, attempt.attempt_id),
        )
        return sequence


def put_blob(connection: apsw.Connection, data: bytes) -> int:
    """Сохранить байты по паре SHA-256 и размера или получить существующий ID."""
    digest = sha256(data).hexdigest()
    connection.execute(
        "INSERT INTO blobs(sha256, size, data) VALUES (?, ?, ?) ON CONFLICT(sha256, size) DO NOTHING",
        (digest, len(data), data),
    )
    return connection.execute("SELECT blob_id FROM blobs WHERE sha256 = ? AND size = ?", (digest, len(data))).get


def put_json_blob(connection: apsw.Connection, value: dict) -> int:
    """Сохранить полные метаданные или отчёт как неизменяемый UTF-8 BLOB."""
    return put_blob(connection, json_text(value).encode("utf-8"))


def put_report(connection: apsw.Connection, attempt: Attempt, report: dict) -> str:
    """Сохранить отчёт после определения исхода в той же транзакции записи.

    Статус, признак публикации и идентификаторы проверяются по текущей
    попытке и указателю источника. Отчёт остаётся привязанным к исходу
    попытки после последующих изменений активной версии.
    """
    if connection.get_autocommit():
        raise StoreError("report_requires_transaction")
    outcome = connection.execute(
        """SELECT a.status, a.published, s.active_version_id FROM attempts AS a JOIN sources AS s USING(source_id)
           WHERE a.attempt_id = ? AND a.source_id = ?""",
        (attempt.attempt_id, attempt.source_id),
    ).fetchone()
    if outcome is None or outcome[0] in ("started", "prepared"):
        raise StoreError("report_outcome_missing")
    status, published, active_version = outcome
    if (report.get("status") != status or report.get("published") is not bool(published)
            or report.get("source_id") != attempt.source_id or report.get("active_version_id") != active_version):
        raise StoreError("report_outcome_mismatch")
    report_id = report["report_id"]
    connection.execute(
        "INSERT INTO reports VALUES (?, ?, ?, ?, ?)",
        (report_id, attempt.attempt_id, attempt.source_id, report.get("version_id"), put_json_blob(connection, report)),
    )
    return report_id


def read_blob(connection: apsw.Connection, blob_id: int, offset: int, limit: int) -> BlobSlice:
    """Прочитать диапазон без загрузки всего BLOB и вернуть digest полных байтов."""
    if type(offset) is not int or type(limit) is not int or offset < 0 or limit <= 0:
        raise ValueError("Недопустимый диапазон BLOB")
    row = connection.execute("SELECT sha256, size FROM blobs WHERE blob_id = ?", (blob_id,)).fetchone()
    if row is None:
        raise StoreError("blob_missing")
    digest, size = row
    if offset > size:
        raise ValueError("Смещение за пределами BLOB")
    with connection.blob_open("main", "blobs", "data", blob_id, False) as blob:
        blob.seek(offset)
        data = blob.read(min(size - offset, limit))
    return BlobSlice(data, digest, size, offset)


def store_profile(connection: apsw.Connection, canonical_json: str, references: dict) -> str:
    """Добавить профиль по SHA-256 канонического JSON и сверить имеющуюся запись."""
    profile_id = sha256(canonical_json.encode("utf-8")).hexdigest()
    canonical_references = json_text(references)
    connection.execute(
        "INSERT INTO embedding_profiles VALUES (?, ?, ?) ON CONFLICT(profile_id) DO NOTHING",
        (profile_id, canonical_json, canonical_references),
    )
    stored = connection.execute(
        "SELECT canonical_json, references_json FROM embedding_profiles WHERE profile_id = ?", (profile_id,),
    ).get
    if stored != (canonical_json, canonical_references):
        raise StoreError("embedding_profile_collision")
    return profile_id


def expected_point_id(generation_id: str, entry_id: str) -> str:
    """Получить стабильный UUIDv5 точки из поколения и канонического ID записи."""
    return str(uuid5(UUID(generation_id), str(UUID(entry_id))))


def put_expected_point(connection: apsw.Connection, generation_id: str, version_id: str, entry_id: str) -> str:
    """Зафиксировать ожидаемую точку без изменения уже подготовленного идентификатора."""
    point_id = expected_point_id(generation_id, entry_id)
    connection.execute(
        "INSERT INTO index_points VALUES (?, ?, ?, ?) ON CONFLICT(generation_id, entry_id) DO NOTHING",
        (generation_id, version_id, entry_id, point_id),
    )
    row = connection.execute(
        "SELECT version_id, point_id FROM index_points WHERE generation_id = ? AND entry_id = ?",
        (generation_id, entry_id),
    ).get
    if row != (version_id, point_id):
        raise StoreError("expected_point_mismatch")
    return point_id


def exclude_source(connection: apsw.Connection, file: str) -> dict:
    """Исключить источник одной транзакцией, сохранив его исторические версии."""
    with write_transaction(connection):
        row = connection.execute(
            """UPDATE sources SET excluded = 1, exclusion_epoch = exclusion_epoch + 1, active_version_id = NULL
               WHERE file = ? RETURNING source_id, exclusion_epoch""",
            (file,),
        ).fetchone()
        if row is None:
            raise StoreError("exclude_source_missing")
        return {"source_id": row[0], "exclusion_epoch": row[1], "excluded": True}


def catalog_state(connection: apsw.Connection) -> tuple[str, int, str]:
    """Прочитать идентификатор корпуса, ревизию и указатель готового поколения."""
    row = connection.execute("SELECT corpus_id, catalog_revision, ready_generation_id FROM corpus").fetchone()
    if row is None or row[2] is None:
        raise StoreError("corpus_uninitialized")
    return row


def switch_generation(connection: apsw.Connection, initial: tuple[str, int, str], candidate: str) -> bool:
    """В транзакции сравнить прежний каталог и атомарно переключить поколение."""
    if connection.get_autocommit():
        raise StoreError("generation_requires_transaction")
    if catalog_state(connection) != initial:
        return False
    corpus, revision, current = initial
    updated = connection.execute(
        """UPDATE generations SET state = 'ready'
           WHERE generation_id = ? AND corpus_id = ? AND source_revision = ? AND state = 'building'
           RETURNING generation_id""",
        (candidate, corpus, revision),
    ).get
    if updated is None:
        raise StoreError("generation_not_prepared")
    connection.execute("UPDATE corpus SET ready_generation_id = ?", (candidate,))
    connection.execute("UPDATE generations SET state = 'retired' WHERE generation_id = ?", (current,))
    return True


def backup_store(source: apsw.Connection, destination: Path, deadline: float) -> None:
    """Скопировать живую базу через SQLite backup API без перезаписи существующего файла."""
    from contextlib import closing
    import os
    from tempfile import NamedTemporaryFile
    from time import monotonic, sleep

    with NamedTemporaryFile(dir=destination.parent, prefix=".rag-backup-", delete=False) as file:
        temporary = Path(file.name)
    try:
        with closing(apsw.Connection(str(temporary))) as target:
            with target.backup("main", source, "main") as backup:
                while not backup.done:
                    if monotonic() >= deadline:
                        raise StoreError("backup_timeout")
                    try:
                        backup.step(128)
                    except (apsw.BusyError, apsw.LockedError):
                        sleep(0.025)
            if target.pragma("quick_check") != "ok":
                raise StoreError("backup_integrity")
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
