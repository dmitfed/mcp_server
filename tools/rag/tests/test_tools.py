"""Сквозные проверки RAG через MCP SDK, SQLite, Qdrant и локальные модели."""

import asyncio
from base64 import b64decode
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
from select import select
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from time import monotonic
from time import sleep
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from mcp_rag_tool.admin import exclude_file, init_corpus, prune_index, rebuild_corpus
from mcp_rag_tool.check import preflight
from mcp_rag_tool.config import load_config
from mcp_rag_tool.inference import InferenceError
from mcp_rag_tool.model_runtime import ATTESTATION_FILE, ROLES, RuntimeErrorCode, launch, stop
from mcp_rag_tool.sqlite_store import StoreError
from mcp_rag_tool.transport import request_json
from test_qdrant_store import QdrantFixture


@contextmanager
def _server(config: Path, rag: Path):
    """Запустить реальное ядро с доверенным файлом модуля и дождаться URL."""
    entry = "from mcp_offline_core.server import main; raise SystemExit(main())"
    command = [sys.executable, "-c", entry, "--config", str(config), "--port", "0"]
    env = {**os.environ, "MCP_RAG_CONFIG": str(rag)}
    with TemporaryFile() as diagnostic, subprocess.Popen(
        command, env=env, stdout=subprocess.PIPE, stderr=diagnostic,
    ) as process:
        try:
            if not select([process.stdout], [], [], 10)[0]:
                raise RuntimeError("MCP не сообщил адрес")
            line = process.stdout.readline()
            if not line:
                diagnostic.seek(0)
                raise RuntimeError(diagnostic.read(3000).decode(errors="replace"))
            url = json.loads(line)["mcp_url"]
            address = urlsplit(url)
            deadline = monotonic() + 5
            while True:
                try:
                    with socket.create_connection((address.hostname, address.port), timeout=0.2):
                        break
                except OSError:
                    if monotonic() >= deadline:
                        raise
                    sleep(0.02)
            yield url
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


@unittest.skipUnless(os.environ.get("MCP_RAG_PROBE_LLAMA") and os.environ.get("MCP_RAG_PROBE_QDRANT"),
                     "требуются локальные бинарники и модели")
class RagMcpTests(QdrantFixture):
    """Пройти публичные инструменты в контрактах с обоими и одним правом."""

    def test_index_search_get_and_minimal_index_right(self):
        """Импортировать контрольный файл, найти его, собрать байты и проверить права."""
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "sources"
            state = root / "state"
            source.mkdir(mode=0o700)
            state.mkdir(mode=0o700)
            sockets = []
            try:
                for _ in ROLES:
                    sock = socket.socket()
                    sockets.append(sock)
                    sock.bind(("127.0.0.1", 0))
                endpoints = [f"http://127.0.0.1:{sock.getsockname()[1]}" for sock in sockets]
            finally:
                for sock in sockets:
                    sock.close()
            bundle = Path(os.environ["MCP_RAG_PROBE_LLAMA"])
            fixtures = Path(__file__).parent / "fixtures"
            lock = fixtures / "artifacts.lock.json"
            models = bundle / "models"
            runtime = state / "runtime"
            rag = root / "rag.toml"
            rag.write_text(f"""
config_version = 1
source_root = "{source}"
state_dir = "{state}"
diagnostics_path = "{root / 'log.jsonl'}"
[qdrant]
url = "{self.url}"
api_key_file = "{self.store.config.api_key_file}"
[inference]
embed_url = "{endpoints[0]}"
rerank_url = "{endpoints[1]}"
describe_url = "{endpoints[2]}"
artifact_lock = "{lock}"
runtime_dir = "{runtime}"
[extract]
docling_model_dir = "{models / 'docling'}"
layout_model_dir = "{models / 'PP-DocLayoutV2'}"
formula_model_dir = "{models / 'PP-FormulaNet_plus-S'}"
tessdata_dir = "{models / 'tessdata'}"
""")
            config = load_config(rag)
            manifest = Path(__file__).resolve().parents[1] / "rag-module.json"
            demo = manifest.parent / "examples/demo-module.json"
            if not demo.is_file():
                demo = Path(__file__).resolve().parents[3] / "examples/demo-module.json"

            def write_mcp(name: str, grants: list[str]) -> Path:
                """Создать конфигурацию экземпляра с тем же манифестом и заданными правами."""
                path = root / name
                path.write_text(f"""config_version = 1
grants = {json.dumps(grants)}
[[modules]]
manifest = "{manifest}"
[[modules]]
manifest = "{demo}"
[execution]
timeout_seconds = 80
""")
                return path

            both = write_mcp("both.toml", ["rag.index", "rag.read"])
            index_only = write_mcp("index.toml", ["rag.index"])
            read_only = write_mcp("read.toml", ["rag.read"])
            none = write_mcp("none.toml", [])
            content = "Площадь прямоугольника равна произведению его сторон. Результат опыта 42."
            (source / "sample.txt").write_text(content, encoding="utf-8")
            (source / "alias.txt").symlink_to(source / "sample.txt")
            code_sources = {entry["path"]: entry["source"] for entry in json.loads(
                (fixtures / "code.json").read_text(encoding="utf-8"),
            )["files"]}
            for filename in ("model.py", "runtime.c"):
                (source / filename).write_text(code_sources[filename], encoding="utf-8")
            asset = b"original unsupported image bytes"
            (source / "retained.png").write_bytes(asset)
            notices = "\n\n".join(f"![No preview](missing-{number}.png)" for number in range(520))
            (source / "report.md").write_text(
                "# Частично извлечённый документ\n\n" + notices + "\n\n![Retained](retained.png)\n",
                encoding="utf-8",
            )
            launch(config, bundle, "cpu", endpoints[3])
            def stop_when_present() -> None:
                """Завершить тестовые роли, пока сохраняется их запись запуска."""
                if runtime.is_dir():
                    stop(runtime)

            self.addCleanup(stop_when_present)
            # В этом сетевом namespace изоляция Writer проверяется
            # отдельно, а остальные этапы идут через реальные процессы.
            with patch("mcp_rag_tool.check.probe_office"):
                preflight(config, "cpu", endpoints[3])
            init_corpus(config, monotonic() + 25)

            async def check_both(url: str) -> str:
                """Вызвать MCP через SDK, проверить реальную выдачу и чтение частей."""
                async with httpx2.AsyncClient(timeout=80, trust_env=False) as http:
                    async with Client(streamable_http_client(url, http_client=http)) as client:
                        tools = {item.name for item in (await client.list_tools()).tools}
                        self.assertTrue({"rag_index", "rag_search", "rag_get", "demo_echo"} <= tools)
                        result = await client.call_tool("rag_index", {"file": "sample.txt"})
                        self.assertFalse(result.is_error, result.content)
                        report = result.structured_content
                        self.assertEqual(report["status"], "published")
                        full_report = await client.call_tool("rag_get", {"id": report["report_id"], "view": "report"})
                        self.assertFalse(full_report.is_error, full_report.content)
                        decoded = json.loads(b64decode(full_report.structured_content["data_base64"]))
                        self.assertEqual(decoded["active_version_id"], report["active_version_id"])
                        again = await client.call_tool("rag_index", {"file": "sample.txt"})
                        self.assertFalse(again.is_error, again.content)
                        self.assertEqual(again.structured_content["status"], "reused")

                        response = await client.call_tool("rag_search", {"query": "Как вычисляется площадь?",
                                                                        "kind": "text", "file": "sample.txt"})
                        self.assertFalse(response.is_error, response.content)
                        (found,) = response.structured_content["matches"]
                        self.assertIn("42", found["excerpt"])
                        metadata = await client.call_tool("rag_get", {"id": found["id"]})
                        self.assertFalse(metadata.is_error, metadata.content)
                        (entry,) = metadata.structured_content["representations"]
                        result = await client.call_tool("rag_get", {"id": found["id"], "view": "content",
                                                                     "representation_id": entry["representation_id"],
                                                                     "length": 5})
                        self.assertFalse(result.is_error, result.content)
                        part = result.structured_content
                        tail = await client.call_tool("rag_get", {"id": found["id"], "view": "content",
                                                                   "representation_id": entry["representation_id"],
                                                                   "offset": part["next_offset"]})
                        full = b64decode(part["data_base64"]) + b64decode(tail.structured_content["data_base64"])
                        self.assertEqual(full.decode("utf-8"), content)
                        self.assertEqual(sha256(full).hexdigest(), part["sha256"])
                        false_ref = await client.call_tool("rag_get", {"id": report["report_id"]})
                        self.assertTrue(false_ref.is_error)
                        malformed = await client.call_tool("rag_get", {"id": "invalid"})
                        self.assertTrue(malformed.is_error)
                        for invalid in ("../sample.txt", "alias.txt"):
                            rejected = await client.call_tool("rag_index", {"file": invalid})
                            self.assertTrue(rejected.is_error)
                        return found["id"]

            async def check_code_search(url: str) -> None:
                """Проверить поиском MCP разные области видимости и файловые объявления."""
                controls = (
                    ("model.py", "Find the Width class method compute that doubles x.", "compute", "Width", 8, "x * 2"),
                    ("model.py", "Find the Length class method compute that returns the square root.",
                     "compute", "Length", 4, "sqrt(x)"),
                    ("runtime.c", "Find the WINDOW_SIZE preprocessor macro that expands to 32.",
                     "WINDOW_SIZE", None, 1, "#define WINDOW_SIZE 32"),
                    ("runtime.c", "Find the file-level max_rows constant.", "max_rows", None, 2, "max_rows = 20"),
                    ("runtime.c", "Find the initializer that assigns WINDOW_SIZE to the Registry limit.",
                     "registry", None, 3, ".limit = WINDOW_SIZE"),
                )
                async with httpx2.AsyncClient(timeout=80, trust_env=False) as http:
                    async with Client(streamable_http_client(url, http_client=http)) as client:
                        for filename in ("model.py", "runtime.c"):
                            indexed = await client.call_tool("rag_index", {"file": filename})
                            self.assertFalse(indexed.is_error, indexed.content)
                            self.assertEqual(indexed.structured_content["status"], "published")
                        for filename, query, symbol, scope, first_line, fragment in controls:
                            with self.subTest(symbol=symbol, scope=scope):
                                response = await client.call_tool("rag_search", {
                                    "query": query, "file": filename, "kind": "code", "limit": 3,
                                })
                                self.assertFalse(response.is_error, response.content)
                                matches = response.structured_content["matches"]
                                self.assertLessEqual(len(matches), 3)
                                self.assertTrue(all(hit["file"] == filename and hit["kind"] == "code" for hit in matches))
                                named = [hit for hit in matches if hit.get("symbol_name") == symbol]
                                self.assertTrue(named, matches)
                                first = named[0]
                                self.assertEqual(first.get("scope"), scope)
                                self.assertIn(fragment, first["excerpt"])
                                self.assertEqual(first["location"]["start_line"], first_line)
                                self.assertEqual(first["location"]["end_line"], first_line + int(scope is not None))
                                metadata = await client.call_tool("rag_get", {"id": first["id"]})
                                self.assertFalse(metadata.is_error, metadata.content)
                                self.assertEqual(metadata.structured_content["symbol_id"], first["symbol_id"])
                                self.assertEqual(metadata.structured_content["location"], first["location"])

                        empty = await client.call_tool("rag_search", {"query": "WINDOW_SIZE", "file": "runtime.c",
                                                                      "kind": "formula"})
                        self.assertFalse(empty.is_error, empty.content)
                        self.assertEqual(empty.structured_content, {"matches": []})
                        for invalid in ({}, {"query": " "}, {"query": "WINDOW_SIZE", "limit": 0},
                                        {"query": "WINDOW_SIZE", "min_score": 2}):
                            result = await client.call_tool("rag_search", invalid)
                            self.assertTrue(result.is_error, invalid)

            async def check_index_only(url: str, material: str) -> None:
                """Проверить минимальный ответ импорта и отказ в чтении и поиске."""
                async with httpx2.AsyncClient(timeout=80, trust_env=False) as http:
                    async with Client(streamable_http_client(url, http_client=http)) as client:
                        result = await client.call_tool("rag_index", {"file": "sample.txt"})
                        self.assertFalse(result.is_error, result.content)
                        self.assertEqual(result.structured_content, {"status": "reused", "published": False})
                        for name, arguments in (("rag_get", {"id": material}), ("rag_search", {"query": "площадь"})):
                            error = await client.call_tool(name, arguments)
                            self.assertTrue(error.is_error)

            async def check_large_report(url: str) -> None:
                """Прочитать опущенное замечание и его исходные байты по возвращённой паре ID."""
                async with httpx2.AsyncClient(timeout=80, trust_env=False) as http:
                    async with Client(streamable_http_client(url, http_client=http)) as client:
                        result = await client.call_tool("rag_index", {"file": "report.md"})
                        self.assertFalse(result.is_error, result.content)
                        shortened = result.structured_content
                        self.assertEqual(shortened["status"], "partial")
                        self.assertGreater(shortened["omitted_issue_count"], 0)
                        data = bytearray()
                        offset = 0
                        while offset is not None:
                            part = await client.call_tool("rag_get", {
                                "id": shortened["report_id"], "view": "report", "offset": offset,
                            })
                            self.assertFalse(part.is_error, part.content)
                            row = part.structured_content
                            data.extend(b64decode(row["data_base64"]))
                            offset = row["next_offset"]
                        self.assertEqual(sha256(data).hexdigest(), row["sha256"])
                        full = json.loads(data)
                        self.assertEqual(full["omitted_issue_count"], 0)
                        retained = full["issues"][-1]
                        self.assertGreater(len(retained["representation_ids"]), 0)
                        for identity in retained["representation_ids"]:
                            obtained = await client.call_tool("rag_get", {
                                "id": retained["material_id"], "view": "content", "representation_id": identity,
                            })
                            self.assertFalse(obtained.is_error, obtained.content)
                            self.assertEqual(b64decode(obtained.structured_content["data_base64"]), asset)
                        meta = await client.call_tool("rag_get", {"id": retained["material_id"], "view": "full_metadata"})
                        self.assertFalse(meta.is_error, meta.content)
                        self.assertEqual(json.loads(b64decode(meta.structured_content["data_base64"]))["kind"], "image")

            async def check_history(url: str, material: str) -> None:
                """Сохранить ссылку после исключения, затем явно вернуть источник."""
                async with httpx2.AsyncClient(timeout=80, trust_env=False) as http:
                    async with Client(streamable_http_client(url, http_client=http)) as client:
                        excluded = await client.call_tool("rag_search", {"query": "площадь", "file": "sample.txt"})
                        self.assertFalse(excluded.is_error)
                        self.assertEqual(excluded.structured_content, {"matches": []})
                        old = await client.call_tool("rag_get", {"id": material})
                        self.assertFalse(old.is_error, old.content)
                        ordinary = await client.call_tool("rag_index", {"file": "sample.txt"})
                        self.assertEqual(ordinary.structured_content["status"], "excluded")
                        explicit = await client.call_tool("rag_index", {"file": "sample.txt", "mode": "publish"})
                        self.assertFalse(explicit.is_error, explicit.content)
                        self.assertEqual(explicit.structured_content["status"], "published")

            async def check_read_or_no_grants(url: str, material: str, allowed: bool) -> None:
                """Подтвердить независимые права на чтение и индексацию."""
                async with httpx2.AsyncClient(timeout=80, trust_env=False) as http:
                    async with Client(streamable_http_client(url, http_client=http)) as client:
                        indexed = await client.call_tool("rag_index", {"file": "sample.txt"})
                        self.assertTrue(indexed.is_error)
                        read = await client.call_tool("rag_get", {"id": material})
                        self.assertEqual(read.is_error, not allowed)
                        found = await client.call_tool("rag_search", {"query": "площадь"})
                        self.assertEqual(found.is_error, not allowed)

            async def check_rebuilt(url: str) -> None:
                """Найти материал в перестроенном поколении после удаления файла."""
                async with httpx2.AsyncClient(timeout=80, trust_env=False) as http:
                    async with Client(streamable_http_client(url, http_client=http)) as client:
                        result = await client.call_tool("rag_search", {
                            "query": "Как вычисляется площадь?", "file": "sample.txt",
                        })
                        self.assertFalse(result.is_error, result.content)
                        self.assertIn("42", result.structured_content["matches"][0]["excerpt"])

            async def unavailable_search_keeps_reading(url: str, material: str) -> None:
                """Отклонить поиск без согласованного профиля и оставить доступ к историческому ID."""
                async with httpx2.AsyncClient(timeout=80, trust_env=False) as http:
                    async with Client(streamable_http_client(url, http_client=http)) as client:
                        result = await client.call_tool("rag_search", {"query": "площадь"})
                        self.assertTrue(result.is_error)
                        result = await client.call_tool("rag_get", {"id": material})
                        self.assertFalse(result.is_error, result.content)
                        echo = await client.call_tool("demo_echo", {"text": "control"})
                        self.assertFalse(echo.is_error, echo.content)

            async def check_reranker_failure(url: str, material: str) -> None:
                """Отклонить непустой реранкинг и сохранить индексацию при отказе реранкера."""
                await unavailable_search_keeps_reading(url, material)
                async with httpx2.AsyncClient(timeout=80, trust_env=False) as http:
                    async with Client(streamable_http_client(url, http_client=http)) as client:
                        (source / "unranked.txt").write_text("Этот источник добавлен без реранкера.")
                        indexed = await client.call_tool("rag_index", {"file": "unranked.txt"})
                        self.assertFalse(indexed.is_error, indexed.content)
                        self.assertEqual(indexed.structured_content["status"], "published")
                        empty = await client.call_tool("rag_search", {"query": "площадь", "file": "missing.txt"})
                        self.assertFalse(empty.is_error, empty.content)
                        self.assertEqual(empty.structured_content, {"matches": []})

            try:
                with _server(both, rag) as url:
                    material = asyncio.run(check_both(url))
                    asyncio.run(check_code_search(url))
                    asyncio.run(check_large_report(url))
                with _server(index_only, rag) as url:
                    asyncio.run(check_index_only(url, material))
                for server_config, allowed in ((read_only, True), (none, False)):
                    with _server(server_config, rag) as url:
                        asyncio.run(check_read_or_no_grants(url, material, allowed))
                denied = subprocess.run([sys.executable, "-m", "mcp_rag_tool.admin", "--config", str(rag),
                                          "--mcp-config", str(read_only), "exclude", "--file", "sample.txt"],
                                        capture_output=True, timeout=10)
                self.assertNotEqual(denied.returncode, 0)
                exclude_file(config, "sample.txt", monotonic() + 10)
                with _server(both, rag) as url:
                    asyncio.run(check_history(url, material))
                (source / "sample.txt").unlink()
                rebuilding = rebuild_corpus(config, monotonic() + 25)
                self.assertEqual(prune_index(config, monotonic() + 25)["deleted_generations"], 1)
                self.assertEqual(init_corpus(config, monotonic() + 25), rebuilding)
                with _server(both, rag) as url:
                    asyncio.run(check_rebuilt(url))
                stop(runtime)
                new_lock = fixtures / "artifacts-mean.lock.json"
                rag.write_text(rag.read_text().replace(str(lock), str(new_lock)))
                updated = load_config(rag)
                running = launch(updated, bundle, "cpu", endpoints[3])
                with _server(both, rag) as url:
                    asyncio.run(unavailable_search_keeps_reading(url, material))
                    for operation in (init_corpus, rebuild_corpus):
                        with self.assertRaisesRegex(RuntimeErrorCode, "runtime_record_unavailable"):
                            operation(updated, monotonic() + 10)

                    def reply_with_old_alias(origin: str, method: str, path: str, deadline: float, **kwargs):
                        """Подставить старый alias в ответ живого эмбеддера с профилем mean."""
                        response = request_json(origin, method, path, deadline, **kwargs)
                        if path == "/v1/embeddings":
                            return {**response, "model": f"rag-embed-{rebuilding['profile_id']}"}
                        return response

                    with (patch("mcp_rag_tool.inference.request_json", reply_with_old_alias),
                          self.assertRaisesRegex(InferenceError, "embedding_alias")):
                        preflight(updated, "cpu", endpoints[3])
                    self.assertFalse((runtime / ATTESTATION_FILE).exists())
                    with patch("mcp_rag_tool.check.probe_office"):
                        proof = preflight(updated, "cpu", endpoints[3])
                    self.assertNotEqual(proof["profile_id"], rebuilding["profile_id"])
                    asyncio.run(unavailable_search_keeps_reading(url, material))
                    with self.assertRaisesRegex(StoreError, "init_profile_incompatible"):
                        init_corpus(updated, monotonic() + 25)
                    changed = rebuild_corpus(updated, monotonic() + 25)
                    self.assertEqual(changed["profile_id"], proof["profile_id"])
                    asyncio.run(check_rebuilt(url))
                    reranker = os.pidfd_open(running["roles"]["reranker"]["pid"])
                    try:
                        signal.pidfd_send_signal(reranker, signal.SIGTERM)
                        self.assertTrue(select([reranker], [], [], 5)[0])
                    finally:
                        os.close(reranker)
                    asyncio.run(check_reranker_failure(url, material))
                    self._stop(self.qdrant_process)
                    asyncio.run(unavailable_search_keeps_reading(url, material))
            finally:
                stop(runtime)
