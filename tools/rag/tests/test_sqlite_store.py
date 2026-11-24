"""Проверки SQLite-инвариантов версий, BLOB и подготовленных точек RAG."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from uuid import uuid4

import apsw

from mcp_rag_tool import sqlite_store as store


class StoreTests(unittest.TestCase):
    """Использовать настоящую локальную SQLite с APSW и внешними ключами."""

    def setUp(self) -> None:
        """Создать новый WAL-корпус для независимой проверки."""
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)
        self.connection = self.enterContext(store.open_store(self.path, create=True))
        self.corpus_id = str(uuid4())
        self.connection.execute("INSERT INTO corpus(singleton, corpus_id) VALUES (1, ?)", (self.corpus_id,))

    def _version(self, attempt: store.Attempt) -> tuple[str, int, int]:
        """Записать версию снимка и исходный BLOB для проверок связей."""
        seq = store.assign_capture_sequence(self.connection, attempt)
        blob = store.put_blob(self.connection, b"source bytes")
        version = str(uuid4())
        self.connection.execute(
            """INSERT INTO versions(version_id, source_id, capture_seq, snapshot_sha256,
                 source_blob_id, created_at, complete, losses) VALUES (?, ?, ?, ?, ?, ?, 1, '[]')""",
            (version, attempt.source_id, seq, "1" * 64, blob, store.now_utc()),
        )
        return version, seq, blob

    def test_source_versions_and_epoch(self) -> None:
        """Ограничить указатель версией источника и повысить ревизию при исключении."""
        db = self.connection
        self.assertEqual(db.pragma("journal_mode"), "wal")
        self.assertEqual(db.pragma("foreign_keys"), 1)
        self.assertEqual(db.pragma("synchronous"), 2)
        self.assertEqual(db.pragma("user_version"), 1)
        self.assertEqual(db.pragma("busy_timeout"), 1000)
        first = store.start_attempt(db, "paper.pdf", "normal")
        second = store.start_attempt(db, "other.pdf", "refresh")
        version, sequence, blob = self._version(first)
        self.assertEqual(store.assign_capture_sequence(db, first), sequence)
        with self.assertRaises(apsw.ConstraintError):
            db.execute("UPDATE sources SET active_version_id = ? WHERE source_id = ?", (version, second.source_id))
        db.execute("UPDATE versions SET state = 'published' WHERE version_id = ?", (version,))
        db.execute(
            "UPDATE sources SET active_version_id = ?, latest_published_seq = ? WHERE source_id = ?",
            (version, sequence, first.source_id),
        )
        self.assertEqual(db.execute("SELECT catalog_revision FROM corpus").get, 1)
        with self.assertRaises(apsw.ConstraintError):
            db.execute("UPDATE sources SET excluded = 1 WHERE source_id = ?", (first.source_id,))
        db.execute(
            """UPDATE sources SET excluded = 1, exclusion_epoch = exclusion_epoch + 1, active_version_id = NULL
               WHERE source_id = ?""", (first.source_id,),
        )
        self.assertEqual(db.execute("SELECT catalog_revision FROM corpus").get, 2)
        retry = store.start_attempt(db, "paper.pdf", "publish")
        self.assertEqual(retry.captured_epoch, 1)
        self.assertEqual(store.assign_capture_sequence(db, retry), sequence + 1)
        with self.assertRaises(apsw.ConstraintError):
            db.execute("INSERT INTO snapshot_resources VALUES (?, 'image.png', 'present', ?, ?)",
                       (version, "2" * 64, blob))
        db.execute("INSERT INTO snapshot_resources VALUES (?, 'image.png', 'missing', NULL, NULL)", (version,))
        self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_blob_reading_and_report_immutability(self) -> None:
        """Сверить побайтовое чтение UTF-8, границу конца и связь отчёта с исходом."""
        db = self.connection
        source = store.start_attempt(db, "input.md", "normal")
        payload = "формула".encode("utf-8")
        blob_id = store.put_blob(db, payload)
        self.assertEqual(store.put_blob(db, payload), blob_id)
        empty = store.put_blob(db, b"")
        self.assertEqual(store.read_blob(db, empty, 0, 5).data, b"")
        with store.open_store(self.path, readonly=True) as reader:
            first = store.read_blob(reader, blob_id, 0, 3)
            tail = store.read_blob(reader, blob_id, first.next_offset, 128)
            self.assertEqual(first.data + tail.data, payload)
            self.assertEqual(first.sha256, sha256(payload).hexdigest())
            self.assertIsNone(tail.next_offset)
            self.assertEqual(store.read_blob(reader, blob_id, len(payload), 3).data, b"")
            with self.assertRaises(ValueError):
                store.read_blob(reader, blob_id, len(payload) + 1, 3)
        report = {
            "report_id": str(uuid4()), "source_id": source.source_id, "version_id": None,
            "active_version_id": None, "status": "excluded", "published": False, "issues": [],
        }
        with store.write_transaction(db):
            db.execute("UPDATE attempts SET status = 'excluded' WHERE attempt_id = ?", (source.attempt_id,))
            store.put_report(db, source, report)
        report_blob = db.execute("SELECT blob_id FROM reports WHERE report_id = ?", (report["report_id"],)).get
        self.assertEqual(json.loads(store.read_blob(db, report_blob, 0, 4096).data), report)
        with self.assertRaises(apsw.ConstraintError):
            db.execute("UPDATE reports SET blob_id = ?", (blob_id,))

    def test_ready_profile_and_expected_points(self) -> None:
        """Связать готовое поколение, описанный объект, поисковую часть и стабильную точку."""
        db = self.connection
        attempt = store.start_attempt(db, "table.pdf", "normal")
        version, _, _ = self._version(attempt)
        material, missing, entry = map(str, (uuid4(), uuid4(), uuid4()))
        db.execute(
            """INSERT INTO materials(material_id, version_id, kind, location, description)
               VALUES(?, ?, 'table', '{"page":2}', 'Площадь прямоугольника'),
                     (?, ?, 'formula', '{"page":2}', NULL)""",
            (material, version, missing, version),
        )
        with self.assertRaises(apsw.ConstraintError):
            db.execute("INSERT INTO search_entries VALUES (?, ?, ?, 0, 'part', '{}')", (entry, version, missing))
        db.execute("INSERT INTO search_entries VALUES (?, ?, ?, 0, 'part', '{}')", (entry, version, material))

        canonical = store.json_text({"dimension": 1024, "metric": "cosine"})
        profile = store.store_profile(db, canonical, {})
        self.assertEqual(profile, sha256(canonical.encode()).hexdigest())
        generation = str(uuid4())
        db.execute("INSERT INTO generations VALUES(?, ?, ?, 'collection', 'building', 0)",
                   (generation, self.corpus_id, profile))
        with self.assertRaises(apsw.ConstraintError):
            db.execute("UPDATE corpus SET ready_generation_id = ?", (generation,))
        db.execute("UPDATE generations SET state = 'ready' WHERE generation_id = ?", (generation,))
        db.execute("UPDATE corpus SET ready_generation_id = ?", (generation,))
        point = store.put_expected_point(db, generation, version, entry)
        self.assertEqual(point, store.expected_point_id(generation, entry))
        self.assertEqual(store.put_expected_point(db, generation, version, entry), point)
        with self.assertRaises(apsw.ConstraintError):
            db.execute("UPDATE generations SET state = 'retired' WHERE generation_id = ?", (generation,))

    def test_backup_preserves_excluded_version_bytes(self) -> None:
        """Прочитать архивный исходник с тем же SHA-256 после копирования рабочей базы."""
        db = self.connection
        attempt = store.start_attempt(db, "old.pdf", "normal")
        version, sequence, original = self._version(attempt)
        with store.write_transaction(db):
            db.execute("UPDATE versions SET state = 'published' WHERE version_id = ?", (version,))
            db.execute(
                "UPDATE sources SET active_version_id = ?, latest_published_seq = ? WHERE source_id = ?",
                (version, sequence, attempt.source_id),
            )
        self.assertEqual(store.exclude_source(db, "old.pdf")["exclusion_epoch"], 1)
        output = self.path / "backup.sqlite3"
        store.backup_store(db, output, monotonic() + 3)
        restored = apsw.Connection(str(output), flags=apsw.SQLITE_OPEN_READONLY)
        self.addCleanup(restored.close)
        self.assertIsNone(restored.execute("SELECT active_version_id FROM sources").get)
        self.assertEqual(restored.execute("SELECT source_blob_id FROM versions WHERE version_id = ?", (version,)).get,
                         original)
        part = store.read_blob(restored, original, 0, 100)
        self.assertEqual(part.sha256, sha256(b"source bytes").hexdigest())
        self.assertEqual(part.data, b"source bytes")
