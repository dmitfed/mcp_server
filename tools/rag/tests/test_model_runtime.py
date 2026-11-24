"""Проверка идентичности четырёх реальных процессов и привязки аттестации."""

from contextlib import nullcontext
import os
from pathlib import Path
from select import select
import signal
import socket
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import patch

from mcp_rag_tool.check import preflight
from mcp_rag_tool.config import ExtractConfig, InferenceConfig, Limits, QdrantConfig, RagConfig
from mcp_rag_tool.inference import AttestedInference
from mcp_rag_tool.extract.office_runtime import OfficeRuntimeError
from mcp_rag_tool.model_runtime import (
    ATTESTATION_FILE, RUNTIME_FILE, ROLES, RuntimeErrorCode, launch, stop, verify_attestation,
)


@unittest.skipUnless(os.environ.get("MCP_RAG_PROBE_LLAMA"), "требуется закреплённый CPU-комплект llama.cpp")
class RuntimeTests(unittest.TestCase):
    """Поднять управляемые роли на изолированных loopback-портах."""

    def test_launch_attest_and_reject_changed_record(self) -> None:
        """Связать профиль с четырьмя процессами, затем отклонить запись после изменения."""
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            runtime_dir = root / "runtime"
            bound = []
            try:
                for _ in ROLES:
                    sock = socket.socket()
                    bound.append(sock)
                    sock.bind(("127.0.0.1", 0))
                endpoints = [f"http://127.0.0.1:{sock.getsockname()[1]}" for sock in bound]
            finally:
                for sock in bound:
                    sock.close()
            lock = Path(__file__).parent / "fixtures" / "artifacts.lock.json"
            inference = InferenceConfig(*endpoints[:3], lock, runtime_dir)
            config = RagConfig(
                root, root, root / "diagnostics.jsonl", QdrantConfig("http://127.0.0.1:6333", root / "key"),
                inference, ExtractConfig(root, root, root, root, ()), Limits(),
            )
            record = launch(config, Path(os.environ["MCP_RAG_PROBE_LLAMA"]), "cpu", endpoints[3])
            try:
                self.assertEqual(set(record["roles"]), set(ROLES))
                self.assertEqual(len({item["socket_inode"] for item in record["roles"].values()}), 4)
                with self.assertRaises(RuntimeErrorCode):
                    verify_attestation(config)
                use_real_writer = os.environ.get("MCP_RAG_PROBE_WRITER") == "1"
                if not use_real_writer:
                    with patch("mcp_rag_tool.check.probe_office", side_effect=OfficeRuntimeError("isolation")):
                        with self.assertRaisesRegex(RuntimeErrorCode, "preflight_word_isolation"):
                            preflight(config, "cpu", endpoints[3])
                    self.assertFalse((runtime_dir / ATTESTATION_FILE).exists())
                # Для запуска внутри Bubblewrap проверка отказа использует
                # подмену, так как вложенные user namespace недоступны.
                with (nullcontext() if use_real_writer else patch("mcp_rag_tool.check.probe_office")) as office:
                    result = preflight(config, "cpu", endpoints[3])
                if office is not None:
                    office.assert_called_once()
                self.assertEqual(result["runtime_id"], record["runtime_id"])
                client = AttestedInference(config)
                (vector,) = client.embed(["площадь прямоугольника"], query=True, deadline=monotonic() + 15)
                self.assertEqual(len(vector), 1024)
                descriptor = os.pidfd_open(record["roles"]["reranker"]["pid"])
                try:
                    signal.pidfd_send_signal(descriptor, signal.SIGTERM)
                    self.assertTrue(select([descriptor], [], [], 5)[0])
                finally:
                    os.close(descriptor)
                client.verify_current()
                with self.assertRaisesRegex(RuntimeErrorCode, "runtime_process_mismatch"):
                    client.rerank("distance", ["formula"], monotonic() + 10)
                (vector,) = client.embed(["метод расчёта"], query=False, deadline=monotonic() + 15)
                self.assertEqual(len(vector), 1024)
                with (runtime_dir / RUNTIME_FILE).open("ab") as stream:
                    stream.write(b"\n")
                with self.assertRaisesRegex(RuntimeErrorCode, "runtime_attestation_mismatch"):
                    client.verify_current()
            finally:
                stop(runtime_dir)
            self.assertFalse((runtime_dir / RUNTIME_FILE).exists())
            self.assertFalse((runtime_dir / ATTESTATION_FILE).exists())
