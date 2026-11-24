"""Регрессии конфигурации локальных служб и минимального журнала RAG."""

import asyncio
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

from mcp_rag_tool.config import ConfigurationError, Limits, load_config, local_http_client, loopback_origin
from mcp_rag_tool.diagnostics import Code, Operation, Stage, record_event


class ConfigurationTests(unittest.TestCase):
    """Проверить загрузку quickstart и границы доверенных ресурсов."""

    def setUp(self) -> None:
        """Собрать минимальный каталог оператора с закрытым ключом и ведомостью."""
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for directory in ("source", "state", "models"):
            (self.root / directory).mkdir(mode=0o700)
        self.key = self.root / "state" / "key"
        self.key.touch(mode=0o600)
        self.key.write_text("fake-test-key\n")
        lock = Path(__file__).parent / "fixtures" / "artifacts.lock.json"
        self.path = self.root / "rag.toml"
        self.body = f"""
config_version = 1
source_root = "{self.root / 'source'}"
state_dir = "{self.root / 'state'}"
diagnostics_path = "{self.root / 'state' / 'diagnostics.jsonl'}"
[qdrant]
url = "http://127.0.0.1:6333/"
api_key_file = "{self.key}"
[inference]
embed_url = "http://127.0.0.1:8181"
rerank_url = "http://[::1]:8182/"
describe_url = "http://127.0.0.1:8183"
artifact_lock = "{lock}"
runtime_dir = "{self.root / 'state' / 'runtime'}"
[extract]
docling_model_dir = "{self.root / 'models'}"
layout_model_dir = "{self.root / 'models'}"
formula_model_dir = "{self.root / 'models'}"
tessdata_dir = "{self.root / 'models'}"
[extract.header_map]
"legacy/**/*.h" = "c"
"""
        self.path.write_text(self.body)

    def test_loads_defaults_and_accepts_runtime_before_launch(self) -> None:
        """Загрузить конфигурацию из окружения и сохранить параметры CPU и IPv6."""
        with patch.dict("os.environ", {"MCP_RAG_CONFIG": str(self.path)}):
            config = load_config()
        self.assertEqual(config.limits, Limits())
        self.assertEqual(config.inference.rerank_url, "http://[::1]:8182")
        self.assertEqual(config.extract.header_map, (("legacy/**/*.h", "c"),))
        self.assertFalse(config.inference.runtime_dir.exists())
        self.assertNotIn("fake-test-key", repr(config))

    def test_rejects_insecure_paths_and_small_candidate_pool(self) -> None:
        """Отклонить общий ключ, открытый каталог запуска и пул размера выдачи."""
        self.key.chmod(0o644)
        with self.assertRaisesRegex(ConfigurationError, "qdrant.api_key_file"):
            load_config(self.path)
        self.key.chmod(0o600)
        runtime = self.root / "state" / "runtime"
        runtime.mkdir(mode=0o755)
        runtime.chmod(0o755)
        with self.assertRaisesRegex(ConfigurationError, "inference.runtime_dir"):
            load_config(self.path)
        runtime.chmod(0o700)
        self.path.write_text(self.body + "\n[limits]\npool_limit = 20\n")
        with self.assertRaisesRegex(ConfigurationError, "limits.pool_limit"):
            load_config(self.path)

    def test_accepts_only_loopback_and_ignores_proxy_environment(self) -> None:
        """Отклонить внешние адреса и учётные данные и убрать прокси окружения."""
        for url in ("http://192.0.2.1:8181", "http://user@127.0.0.1:8181", "http://[::1]:8181/path"):
            with self.subTest(url=url), self.assertRaises(ConfigurationError):
                loopback_origin(url, "url")
        async def check_client() -> None:
            """Проверить настройки того же асинхронного клиента, который используют службы."""
            async with local_http_client("http://127.0.0.1:8181") as client:
                self.assertFalse(client.trust_env)
                self.assertFalse(client.follow_redirects)
        with patch.dict("os.environ", {"HTTP_PROXY": "http://192.0.2.1:1080"}):
            asyncio.run(check_client())


class DiagnosticsTests(unittest.TestCase):
    """Проверить запись безопасных метаданных и отказ писать через ссылку."""

    def test_logs_only_fixed_fields(self) -> None:
        """Добавить два события и проверить точный набор полей и время UTC."""
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "events.jsonl"
            call = uuid4()
            self.assertTrue(record_event(path, Operation.INDEX, Stage.ACCESS, Code.ACCESS_DENIED, call_id=call))
            self.assertTrue(record_event(path, Operation.SEARCH, Stage.RERANKING, Code.RERANKING_FAILED))
            with self.assertRaises(TypeError):
                record_event(path, Operation.SEARCH, Stage.RERANKING, "sensitive input")
            first, second = map(json.loads, path.read_text().splitlines())
            self.assertEqual(set(first), {"time", "operation", "stage", "code", "call_id"})
            self.assertEqual(set(second), {"time", "operation", "stage", "code"})
            self.assertEqual(first["call_id"], str(call))
            self.assertEqual(datetime.fromisoformat(first["time"]).utcoffset().total_seconds(), 0)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

            alias = Path(temporary) / "alias.jsonl"
            alias.symlink_to(path)
            self.assertFalse(record_event(alias, Operation.GET, Stage.SQLITE, Code.SQLITE_FAILED))
