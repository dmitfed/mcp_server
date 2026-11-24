"""Регрессия точного поиска и идемпотентной записи на закреплённом Qdrant."""

import os
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from time import monotonic, sleep
import unittest
from unittest.mock import patch
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from mcp_rag_tool.config import QdrantConfig
from mcp_rag_tool.qdrant_store import Point, QdrantError, QdrantStore, collection_name


@unittest.skipUnless(os.environ.get("MCP_RAG_PROBE_QDRANT"), "требуется закреплённый бинарник Qdrant")
class QdrantFixture(unittest.TestCase):
    """Предоставить локальную службу во временном каталоге."""

    def setUp(self) -> None:
        """Запустить собственный экземпляр на свободном loopback-порту с ключом."""
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        binary = Path(os.environ["MCP_RAG_PROBE_QDRANT"]).resolve()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        config = root / "qdrant.yaml"
        config.write_text(f"""
storage:
  storage_path: "{root / 'storage'}"
service:
  host: 127.0.0.1
  http_port: {port}
  grpc_port: null
  api_key: test-local-qdrant-key
telemetry_disabled: true
""")
        key = root / "key"
        key.touch(mode=0o600)
        key.write_text("test-local-qdrant-key\n")
        startup_log = self.enterContext(TemporaryFile())
        process = subprocess.Popen([str(binary), "--config-path", str(config)], cwd=root,
                                   stdout=startup_log, stderr=subprocess.STDOUT)
        self.addCleanup(self._stop, process)
        self.qdrant_process = process
        opener = build_opener(ProxyHandler({}))
        deadline = monotonic() + 12
        while monotonic() < deadline and process.poll() is None:
            try:
                request = Request(self.url + "/healthz", headers={"api-key": "test-local-qdrant-key"})
                with opener.open(request, timeout=0.5):
                    break
            except (OSError, URLError):
                sleep(0.05)
        else:
            startup_log.seek(0)
            self.fail(startup_log.read(2048).decode(errors="replace"))
        self.store = QdrantStore(QdrantConfig(self.url, key))

    @staticmethod
    def _stop(process: subprocess.Popen) -> None:
        """Остановить только тестовый процесс и дождаться освобождения каталога."""
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


class QdrantTests(QdrantFixture):
    """Проверить запись, выборку и инициализацию на реальном Qdrant."""

    def test_pre_limit_filters_and_unoptimized_updates(self) -> None:
        """Отобрать активную точку по двум фильтрам сразу после записи и проверить удаление."""
        deadline = monotonic() + 12
        collection = collection_name(str(uuid4()), str(uuid4()))
        self.store.ensure_collection(collection, deadline)
        self.store.ensure_collection(collection, deadline)
        active, inactive = str(uuid4()), str(uuid4())
        direction = [1.0] + [0.0] * 1023
        alternate = [0.5, 0.5] + [0.0] * 1022
        points = [
            Point(str(uuid4()), inactive, str(uuid4()), str(uuid4()), "table", "paper.pdf", direction, "inactive"),
            Point(str(uuid4()), active, str(uuid4()), str(uuid4()), "text", "paper.pdf", direction),
            Point(str(uuid4()), active, str(uuid4()), str(uuid4()), "table", "other.pdf", direction, "other file"),
            Point(str(uuid4()), active, str(uuid4()), str(uuid4()), "table", "paper.pdf", alternate, "expected"),
        ]
        self.store.upsert(collection, points, deadline)
        self.store.upsert(collection, points, deadline)
        self.store.verify_expected(collection, {point.point_id: point.payload() for point in points}, deadline)

        result = self.store.query(collection, direction, [active], 1, deadline, kind="table", file="paper.pdf")
        self.assertEqual([hit.point_id for hit in result], [points[-1].point_id])
        self.store.delete_points(collection, [points[-1].point_id], deadline)
        self.assertEqual(self.store.query(collection, direction, [active], 1, deadline,
                                          kind="table", file="paper.pdf"), [])
        with self.assertRaises(QdrantError):
            self.store.verify_expected(collection, {points[-1].point_id: points[-1].payload()}, deadline)
        self.store.delete_collection(collection, deadline)
        self.store.delete_collection(collection, deadline)

    def test_init_reuses_generation_and_rolls_back_changed_attestation(self) -> None:
        """Инициализировать действующую коллекцию только при подтверждении той же аттестации."""
        from mcp_rag_tool.admin import init_corpus
        from mcp_rag_tool.config import ExtractConfig, InferenceConfig, Limits, RagConfig, load_artifact_lock
        from mcp_rag_tool.inference import InferenceError, profile_from_lock
        from mcp_rag_tool.sqlite_store import StoreError, open_store

        with TemporaryDirectory() as temporary:
            state = Path(temporary)
            fixtures = Path(__file__).parent / "fixtures"
            lock = fixtures / "artifacts.lock.json"
            config = RagConfig(
                state, state, state / "diagnostics.jsonl", self.store.config,
                InferenceConfig(self.url, self.url, self.url, lock, state / "runtime"),
                ExtractConfig(state, state, state, state, ()), Limits(),
            )
            deadline = monotonic() + 15
            with patch("mcp_rag_tool.admin.AttestedInference") as client:
                client.return_value.profile = profile_from_lock(load_artifact_lock(lock))
                client.return_value.verify_current.side_effect = InferenceError("runtime_changed")
                with self.assertRaisesRegex(InferenceError, "runtime_changed"):
                    init_corpus(config, deadline)
                with open_store(state, readonly=True) as db:
                    self.assertIsNone(db.execute("SELECT ready_generation_id FROM corpus").get)
                    self.assertEqual(db.execute("SELECT count(*) FROM generations").get, 0)
                client.return_value.verify_current.side_effect = None
                first = init_corpus(config, deadline)
                self.assertEqual(init_corpus(config, deadline), first)
                client.return_value.profile = profile_from_lock(load_artifact_lock(fixtures / "artifacts-mean.lock.json"))
                with self.assertRaisesRegex(StoreError, "init_profile_incompatible"):
                    init_corpus(config, deadline)
                with open_store(state, readonly=True) as db:
                    self.assertEqual(db.execute("SELECT ready_generation_id FROM corpus").get, first["generation_id"])
                    self.assertEqual(db.execute("SELECT count(*) FROM generations").get, 1)
