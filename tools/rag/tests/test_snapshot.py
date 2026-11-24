"""Проверка путей, неизменяемых снимков и общей межпроцессной блокировки."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
import unittest
from uuid import uuid4

from mcp_rag_tool.config import Limits
from mcp_rag_tool.index import SnapshotError, maintenance_lock, normalize_file, read_corpus_file, take_snapshot
from mcp_rag_tool.sqlite_store import open_store, start_attempt


class SnapshotTests(unittest.TestCase):
    """Проверить независимую фиксацию входных файлов под одним корнем."""

    def test_snapshot_detects_missing_resource_and_rejects_symlink(self) -> None:
        """Сменить состояние вложения, затем проверить запрет ссылки на внешний файл."""
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, state = root / "corpus", root / "state"
            source.mkdir()
            state.mkdir()
            (source / "a.md").write_bytes(b"# Input")
            (root / "outside.png").write_bytes(b"outside")
            config = SimpleNamespace(source_root=source, state_dir=state, limits=Limits())
            deadline = monotonic() + 5

            def discover(_: bytes) -> list[str]:
                """Указать одно и то же вложение во всех пробах снимка."""
                return ["asset.png", "asset.png"]

            with open_store(state, create=True) as db:
                db.execute("INSERT INTO corpus(singleton, corpus_id) VALUES (1, ?)", (str(uuid4()),))
                first = take_snapshot(config, db, start_attempt(db, "a.md", "normal"), "a.md", deadline,
                                      discover=discover)
                self.assertEqual(first.resources[0].state, "missing")
                (source / "asset.png").write_bytes(b"image")
                second = take_snapshot(config, db, start_attempt(db, "a.md", "normal"), "a.md", deadline,
                                       discover=discover)
                self.assertNotEqual(first.digest, second.digest)
                self.assertEqual(second.sequence, first.sequence + 1)
                self.assertEqual(second.resources[0].data, b"image")
                (source / "link").symlink_to(root, target_is_directory=True)
                with self.assertRaises(SnapshotError):
                    read_corpus_file(source, "link/outside.png", 100, deadline)
                (source / "outside.png").symlink_to(root / "outside.png")
                with self.assertRaises(SnapshotError):
                    read_corpus_file(source, "outside.png", 100, deadline)
                self.assertEqual(normalize_file("🙂" * 1024), "🙂" * 1024)
                for name in ("/literal", "missing/../outside.png", "🙂" * 1025, chr(0xD800)):
                    with self.assertRaises(SnapshotError):
                        normalize_file(name)

    def test_exclusive_lock_waits_for_another_process(self) -> None:
        """Удерживать разделяемый flock и подтвердить таймаут эксклюзивного клиента."""
        program = """
from pathlib import Path
from sys import argv
from time import monotonic
from mcp_rag_tool.index import SnapshotError, maintenance_lock
try:
    with maintenance_lock(Path(argv[1]), exclusive=True, deadline=monotonic() + 0.2):
        print("locked")
except SnapshotError as error:
    print(str(error))
"""
        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            with maintenance_lock(path, exclusive=False, deadline=monotonic() + 3):
                out = subprocess.check_output([sys.executable, "-c", program, temporary], text=True, timeout=3)
                self.assertEqual(out.strip(), "snapshot_timeout")
            out = subprocess.check_output([sys.executable, "-c", program, temporary], text=True, timeout=3)
            self.assertEqual(out.strip(), "locked")
