"""Локальные административные операции корпуса и поискового индекса."""

import argparse
from contextlib import suppress
import json
from pathlib import Path
from time import monotonic
from uuid import uuid4

import apsw
from mcp_offline_core.registry import ConfigurationError as CoreConfigurationError
from mcp_offline_core.registry import load_configuration

from .config import ConfigurationError, RagConfig, load_artifact_lock, load_config
from .diagnostics import Code, Operation, Stage, record_event
from .index import SnapshotError, _Entry, _file_lock, maintenance_lock, normalize_file, upload_entries
from .inference import AttestedInference, InferenceError
from .model_runtime import RuntimeErrorCode
from .qdrant_store import QdrantError, QdrantStore, collection_name
from .sqlite_store import (
    StoreError, catalog_state, exclude_source, open_store, put_expected_point, store_profile, switch_generation,
    write_transaction,
)


_READY = """
SELECT c.corpus_id, c.ready_generation_id, g.profile_id, g.collection
FROM corpus AS c LEFT JOIN generations AS g ON c.ready_generation_id = g.generation_id
"""


def init_corpus(config: RagConfig, deadline: float) -> dict:
    """Подтвердить пустую коллекцию и атомарно опубликовать первый указатель корпуса.

    Общая блокировка защищает заготовку до публикации. Отдельная
    блокировка упорядочивает одновременные init. Имя коллекции заранее
    сохраняется в SQLite, чтобы после остановки процесса очистка могла
    найти коллекцию по записи поколения.
    """
    qdrant = QdrantStore(config.qdrant)
    with (maintenance_lock(config.state_dir, exclusive=False, deadline=deadline),
          _file_lock(config.state_dir / "init.lock", exclusive=True, deadline=deadline)):
        client = AttestedInference(config)
        profile = client.profile
        references = load_artifact_lock(config.inference.artifact_lock)["checks"]
        with open_store(config.state_dir, create=True) as db:
            starting = db.execute(_READY).fetchone()
            if starting is not None and starting[1] is not None:
                corpus_id, generation_id, profile_id, collection = starting
                if profile_id != profile.profile_id:
                    raise StoreError("init_profile_incompatible")
                qdrant.check_collection(collection, deadline)
                with write_transaction(db):
                    client.verify_current()
                    if db.execute(_READY).fetchone() != starting:
                        raise StoreError("init_state_changed")
                return {"corpus_id": corpus_id, "generation_id": generation_id, "profile_id": profile_id}

            corpus_id = starting[0] if starting is not None else str(uuid4())
            generation_id = str(uuid4())
            collection = collection_name(corpus_id, generation_id)
            with write_transaction(db):
                if db.execute(_READY).fetchone() != starting:
                    raise StoreError("init_state_changed")
                if starting is None:
                    db.execute("INSERT INTO corpus(singleton, corpus_id) VALUES (1, ?)", (corpus_id,))
                profile_id = store_profile(db, profile.canonical_json, {
                    "embedding": references["embedding"], "embedding_abs_tolerance": references["embedding_abs_tolerance"],
                })
                baseline = db.execute("SELECT catalog_revision FROM corpus").get
                db.execute("INSERT INTO generations VALUES (?, ?, ?, ?, 'building', ?)",
                           (generation_id, corpus_id, profile_id, collection, baseline))
            try:
                qdrant.ensure_collection(collection, deadline)
                with write_transaction(db):
                    client.verify_current()
                    if db.execute(_READY).fetchone() != (corpus_id, None, None, None):
                        raise StoreError("init_state_changed")
                    db.execute("UPDATE generations SET state = 'ready' WHERE generation_id = ?", (generation_id,))
                    db.execute("UPDATE corpus SET ready_generation_id = ?", (generation_id,))
            except (RuntimeError, apsw.Error, OSError):
                # Запись поколения нужна следующей очистке, пока Qdrant
                # не подтвердит удаление коллекции этой попытки.
                with suppress(apsw.Error, QdrantError, ConfigurationError, OSError):
                    active = db.execute("SELECT ready_generation_id FROM corpus").get
                    if active != generation_id:
                        qdrant.delete_collection(collection, min(deadline, monotonic() + 3))
                        with write_transaction(db):
                            db.execute("DELETE FROM generations WHERE generation_id = ?", (generation_id,))
                raise
            return {"corpus_id": corpus_id, "generation_id": generation_id, "profile_id": profile_id}


def exclude_file(config: RagConfig, file: str, deadline: float) -> dict:
    """Снять активный указатель, не изменяя исходные BLOB и прежние отчёты."""
    relative = normalize_file(file)
    with maintenance_lock(config.state_dir, exclusive=False, deadline=deadline), open_store(config.state_dir) as db:
        return exclude_source(db, relative)


def rebuild_corpus(config: RagConfig, deadline: float) -> dict:
    """Подготовить новое поколение по текстам SQLite и переключить его после сверки.

    При конкурентном изменении каталога перечитываем его снимок в
    пределах того же дедлайна. Смена аттестованного процесса завершает
    попытку, чтобы другой запуск пересчитал все векторы заново.
    """
    qdrant = QdrantStore(config.qdrant)
    with maintenance_lock(config.state_dir, exclusive=False, deadline=deadline), open_store(config.state_dir) as db:
        client = AttestedInference(config)
        references = load_artifact_lock(config.inference.artifact_lock)["checks"]
        profile = client.profile
        while monotonic() < deadline:
            with db:
                initial = catalog_state(db)
                rows = db.execute(
                    """SELECT e.version_id, e.material_id, e.entry_id, s.file, m.kind, e.text, m.description
                       FROM sources AS s JOIN search_entries AS e ON e.version_id = s.active_version_id
                       JOIN materials AS m USING(material_id)
                       WHERE s.excluded = 0 ORDER BY s.file, e.material_id, e.part_number"""
                ).fetchall()
            corpus, revision, _ = initial
            generation = str(uuid4())
            collection = collection_name(corpus, generation)
            entries = []
            with write_transaction(db):
                if catalog_state(db) != initial:
                    continue
                store_profile(db, profile.canonical_json, {"embedding": references["embedding"],
                              "embedding_abs_tolerance": references["embedding_abs_tolerance"]})
                db.execute("INSERT INTO generations VALUES (?, ?, ?, ?, 'building', ?)",
                           (generation, corpus, profile.profile_id, collection, revision))
                for version, material, entry, file, kind, text, description in rows:
                    point = put_expected_point(db, generation, version, entry)
                    entries.append(_Entry(point, version, material, entry, file, kind, text, description))
            qdrant.ensure_collection(collection, deadline)
            upload_entries(client, qdrant, collection, entries, deadline)
            qdrant.check_collection(collection, deadline)
            with write_transaction(db):
                if monotonic() >= deadline:
                    raise StoreError("rebuild_timeout")
                client.verify_current()
                if switch_generation(db, initial, generation):
                    return {"corpus_id": corpus, "generation_id": generation, "profile_id": profile.profile_id}
                db.execute("UPDATE generations SET state = 'retired' WHERE generation_id = ?", (generation,))
        raise StoreError("rebuild_timeout")


def prune_index(config: RagConfig, deadline: float) -> dict:
    """Удалить точки неактивных версий и коллекции неприменяемых поколений.

    После прерванного первого init строка корпуса уже существует с
    пустым указателем. В этом случае очистке доступны все его заготовки.
    """
    qdrant = QdrantStore(config.qdrant)
    with maintenance_lock(config.state_dir, exclusive=True, deadline=deadline), open_store(config.state_dir) as db:
        active = db.execute(_READY).fetchone()
        if active is None:
            raise StoreError("corpus_uninitialized")
        _, ready, _, collection = active
        inactive = []
        if ready is not None:
            inactive = db.execute(
                """SELECT p.point_id FROM index_points AS p JOIN versions AS v USING(version_id)
                   JOIN sources AS s USING(source_id)
                   WHERE p.generation_id = ? AND p.version_id IS NOT s.active_version_id""",
                (ready,),
            ).fetchall()
            qdrant.check_collection(collection, deadline)
            qdrant.delete_points(collection, (point for (point,) in inactive), deadline)
        obsolete = db.execute("SELECT generation_id, collection FROM generations WHERE generation_id IS NOT ?",
                              (ready,)).fetchall()
        for _, name in obsolete:
            qdrant.delete_collection(name, deadline)
        with write_transaction(db):
            db.executemany("DELETE FROM index_points WHERE point_id = ?", inactive)
            for generation, _ in obsolete:
                db.execute("DELETE FROM index_points WHERE generation_id = ?", (generation,))
                db.execute("DELETE FROM generations WHERE generation_id = ?", (generation,))
        return {"deleted_points": len(inactive), "deleted_generations": len(obsolete)}


def main() -> None:
    """Применить права экземпляра MCP и выполнить запрошенную команду оператора."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--mcp-config", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init")
    exclude = commands.add_parser("exclude")
    exclude.add_argument("--file", required=True)
    commands.add_parser("rebuild")
    commands.add_parser("prune-index")
    args = parser.parse_args()

    config = None
    stage = Stage.CONFIGURATION
    code = Code.INVALID_CONFIGURATION
    try:
        config = load_config(args.config)
        grants = load_configuration(args.mcp_config).grants
        stage, code = Stage.ACCESS, Code.ACCESS_DENIED
        if "rag.index" not in grants:
            raise PermissionError("permission_denied")
        stage, code = Stage.PUBLICATION, Code.INTEGRITY_ERROR
        deadline = monotonic() + config.limits.index_timeout_seconds
        if args.command == "exclude":
            result = exclude_file(config, args.file, deadline)
        else:
            handlers = {"init": init_corpus, "rebuild": rebuild_corpus, "prune-index": prune_index}
            result = handlers[args.command](config, deadline)
    except (ConfigurationError, CoreConfigurationError, OSError, PermissionError, SnapshotError,
            StoreError, QdrantError, RuntimeErrorCode, InferenceError, apsw.Error) as error:
        if isinstance(error, QdrantError):
            stage, code = Stage.QDRANT, Code.QDRANT_FAILED
        elif isinstance(error, apsw.Error):
            stage, code = Stage.SQLITE, Code.SQLITE_FAILED
        elif isinstance(error, (RuntimeErrorCode, InferenceError)):
            stage, code = Stage.PROFILE, Code.PROFILE_MISMATCH
        if config is not None:
            record_event(config.diagnostics_path, Operation(args.command), stage, code)
        parser.exit(1, code.value + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
