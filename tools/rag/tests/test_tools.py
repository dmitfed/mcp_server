"""Сквозные проверки RAG через MCP SDK, SQLite, Qdrant и локальные модели."""

import asyncio
from base64 import b64decode
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from select import select
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Event
from time import monotonic
from time import sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit
from uuid import uuid4

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from mcp_offline_core.worker import InvocationContext, encode_message
from mcp_rag_tool.admin import exclude_file, init_corpus, prune_index, rebuild_corpus
from mcp_rag_tool.check import preflight
from mcp_rag_tool.config import Limits, QdrantConfig, RagConfig, load_config
from mcp_rag_tool.extract.material import Material, Representation
from mcp_rag_tool.index import SnapshotError, _expected_payloads, index_file, upload_entries
from mcp_rag_tool.inference import InferenceError
from mcp_rag_tool.model_runtime import ATTESTATION_FILE, ROLES, RuntimeErrorCode, launch, stop
from mcp_rag_tool.sqlite_store import StoreError, open_store
from mcp_rag_tool.tools import rag_search
from mcp_rag_tool.transport import request_json
from test_publication import _DeterministicInference
from test_qdrant_store import QdrantFixture


_FIXTURES = Path(__file__).resolve().parent / "fixtures"
_MANIFEST = _FIXTURES.parents[1] / "rag-module.json"
_SNAPSHOT_QUERY = "T029 snapshot before commit"
_OLD_TEXT = "Obsolete candidate"
_ACTIVE_TEXT = "Currently visible control"
_PENDING_TEXT = "Prepared candidate"
_TABLE_HEADER = "SERIES_ALPHA"
_TABLE_VALUE = "98241"


@contextmanager
def _server(config: Path, rag: Path, *, log: Path | None = None):
    """Запустить реальное ядро с доверенным файлом модуля и дождаться URL."""
    entry = "from mcp_offline_core.server import main; raise SystemExit(main())"
    command = [sys.executable, "-c", entry, "--config", str(config), "--port", "0"]
    imports = os.pathsep.join(filter(None, (str(_FIXTURES.parent), os.environ.get("PYTHONPATH"))))
    env = {**os.environ, "MCP_RAG_CONFIG": str(rag), "PYTHONPATH": imports}
    with (log.open("w+b") if log is not None else TemporaryFile()) as diagnostic, subprocess.Popen(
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


def _write_search_config(
    root: Path, qdrant: QdrantConfig, models: Path, endpoints: list[str], *, pool_limit: int = 32,
) -> tuple[Path, RagConfig]:
    """Настроить отдельный корпус с тем же TOML, который загружает MCP."""
    source, state = root / "sources", root / "state"
    source.mkdir(mode=0o700)
    state.mkdir(mode=0o700)
    path = root / "rag.toml"
    path.write_text(f"""
config_version = 1
source_root = {json.dumps(str(source))}
state_dir = {json.dumps(str(state))}
diagnostics_path = {json.dumps(str(root / 'rag.jsonl'))}
[qdrant]
url = {json.dumps(qdrant.url)}
api_key_file = {json.dumps(str(qdrant.api_key_file))}
[inference]
embed_url = {json.dumps(endpoints[0])}
rerank_url = {json.dumps(endpoints[1])}
describe_url = {json.dumps(endpoints[2])}
artifact_lock = {json.dumps(str(_FIXTURES / 'artifacts.lock.json'))}
runtime_dir = {json.dumps(str(state / 'runtime'))}
[extract]
docling_model_dir = {json.dumps(str(models / 'docling'))}
layout_model_dir = {json.dumps(str(models / 'PP-DocLayoutV2'))}
formula_model_dir = {json.dumps(str(models / 'PP-FormulaNet_plus-S'))}
tessdata_dir = {json.dumps(str(models / 'tessdata'))}
[limits]
pool_limit = {pool_limit}
""", encoding="utf-8")
    return path, load_config(path)


def _write_search_host(root: Path, manifest: Path) -> Path:
    """Запустить тестовый хост с обоими правами и бюджетом импорта PDF."""
    config = root / "mcp.toml"
    config.write_text(f"""
config_version = 1
grants = ["rag.index", "rag.read"]
[[modules]]
manifest = {json.dumps(str(manifest))}
[execution]
timeout_seconds = 240
""", encoding="utf-8")
    return config


class _SearchInference(_DeterministicInference):
    """Задать порядок кандидатов для проверок с реальными хранилищами."""

    def __init__(self, config: RagConfig):
        """Взять профиль корпуса и каталог для барьера между поиском и публикацией."""
        super().__init__(config)
        self.state = config.state_dir

    def embed(self, texts, *, query: bool, deadline: float) -> list[list[float]]:
        """Поставить устаревшие и неподтверждённые версии выше видимой версии."""
        if query and texts == [_SNAPSHOT_QUERY]:
            # Вызов эмбеддера выполняется после чтения активных версий.
            # Файловый барьер виден отдельному исполнителю MCP и тесту.
            (self.state / "search-ready").touch()
            while not (self.state / "search-resume").exists():
                if monotonic() >= deadline:
                    raise TimeoutError("search snapshot barrier timed out")
                sleep(0.01)
        return [
            [1.0, 0.0] + [0.0] * 1022 if query or _OLD_TEXT in text or _PENDING_TEXT in text
            else [0.0, 1.0] + [0.0] * 1022 for text in texts
        ]

    def rerank(self, query: str, texts: list[str], deadline: float) -> list[float]:
        """Поставить целевую ячейку первой, а соседние части её таблицы выше второй таблицы."""
        return [0.99 if _TABLE_VALUE in text else 0.8 if _TABLE_HEADER in text else 0.2 for text in texts]


def search_with_test_inference(arguments: dict, context: InvocationContext) -> dict:
    """Заменить только модель в доверенном тестовом манифесте исполнителя MCP."""
    with patch("mcp_rag_tool.inference.AttestedInference", _SearchInference):
        return rag_search(arguments, context)


async def _call(client: Client, name: str, arguments: dict) -> dict:
    """Вернуть успешный структурированный ответ SDK с названием вызова при отказе."""
    result = await client.call_tool(name, arguments)
    if result.is_error or not isinstance(result.structured_content, dict):
        raise AssertionError((name, arguments, result.content))
    return result.structured_content


class SearchHandlerTests(unittest.TestCase):
    """Проверить границу между политикой инструмента и выполнением поиска."""

    def test_access_and_input_checks_precede_search_dependencies(self) -> None:
        """Отклонить вызов до загрузки конфигурации и обращения к поиску."""
        denied = InvocationContext(frozenset({"rag.index"}))
        allowed = InvocationContext(frozenset({"rag.read"}))
        with (patch("mcp_rag_tool.tools.load_config") as load,
              patch("mcp_rag_tool.tools.search_materials") as search):
            with self.assertRaisesRegex(PermissionError, "rag.read"):
                rag_search({"query": " "}, denied)
            for arguments, error in (
                ({"query": " \t\n"}, ValueError),
                ({"query": "before\x00after"}, ValueError),
                ({"query": "\ud800"}, UnicodeEncodeError),
                ({"query": "calibration", "file": "../outside.pdf"}, SnapshotError),
            ):
                with self.subTest(arguments=arguments), self.assertRaises(error):
                    rag_search(arguments, allowed)
            load.assert_not_called()
            search.assert_not_called()

    def test_search_uses_operator_defaults_and_explicit_client_values(self) -> None:
        """Передать бюджеты оператора и сохранить явный нулевой порог запроса."""
        allowed = InvocationContext(frozenset({"rag.read"}))
        config = SimpleNamespace(limits=Limits(default_min_score=0.6, search_timeout_seconds=7.5))
        response = {"matches": []}
        with (patch("mcp_rag_tool.tools.load_config", return_value=config),
              patch("mcp_rag_tool.tools.monotonic", return_value=100.0),
              patch("mcp_rag_tool.tools.search_materials", return_value=response) as search):
            self.assertEqual(rag_search({"query": "calibration"}, allowed), response)
            search.assert_called_once_with(config, "calibration", 5, 107.5, kind=None, file=None, threshold=0.6)
            search.reset_mock()
            arguments = {
                "query": "calibration", "limit": 20, "kind": "formula", "file": "papers/result.pdf", "min_score": 0,
            }
            self.assertEqual(rag_search(arguments, allowed), response)
            search.assert_called_once_with(config, "calibration", 20, 107.5,
                                           kind="formula", file="papers/result.pdf", threshold=0)


class SearchSnapshotTests(QdrantFixture):
    """Проверить согласованность отбора, части таблиц и бюджет через MCP."""

    @contextmanager
    def _corpus(self, *, pool_limit: int = 32):
        """Поднять отдельный корпус, оставив реальные SQLite, Qdrant и исполнитель."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / "models"
            for folder in ("docling", "PP-DocLayoutV2", "PP-FormulaNet_plus-S", "tessdata"):
                (models / folder).mkdir(parents=True)
            rag, config = _write_search_config(root, self.store.config, models, [self.url] * 3,
                                               pool_limit=pool_limit)
            manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
            search = next(tool for tool in manifest["tools"] if tool["name"] == "rag_search")
            search["handler"] = "test_tools:search_with_test_inference"
            test_manifest = root / "rag-module.json"
            test_manifest.write_text(json.dumps(manifest), encoding="utf-8")
            with patch("mcp_rag_tool.admin.AttestedInference", _SearchInference):
                generation = init_corpus(config, monotonic() + 15)["generation_id"]
            with _server(_write_search_host(root, test_manifest), rag) as url:
                yield config, generation, url

    def _index(self, config: RagConfig, file: str) -> dict:
        """Подготовить и подтвердить точки штатным импортом с управляемыми оценками."""
        with patch("mcp_rag_tool.index.AttestedInference", _SearchInference):
            return index_file(config, file, "normal", True, monotonic() + 40)

    def test_search_filters_obsolete_and_prepared_points_across_commit(self) -> None:
        """Сохранить один снимок на запрос при публикации более близкой версии."""
        with self._corpus() as (config, generation, url):
            name = "observations.md"
            source = config.source_root / name
            pool = config.limits.pool_limit
            source.write_text("\n\n".join(f"{_OLD_TEXT} {number}." for number in range(pool + 1)), encoding="utf-8")
            obsolete = self._index(config, name)["active_version_id"]
            source.write_text(_ACTIVE_TEXT + "\n", encoding="utf-8")
            visible = self._index(config, name)["active_version_id"]
            source.write_text("\n\n".join(f"{_PENDING_TEXT} {number}." for number in range(pool + 1)),
                              encoding="utf-8")
            points_applied, can_publish = Event(), Event()

            def pause_after_upload(*args, **kwargs) -> None:
                """Дождаться подтверждения Qdrant и задержать коммит SQLite."""
                upload_entries(*args, **kwargs)
                points_applied.set()
                if not can_publish.wait(30):
                    raise TimeoutError("publication barrier timed out")

            def verify_competitors() -> str:
                """Подтвердить физические точки и их преимущество без фильтра активных версий."""
                with open_store(config.state_dir, readonly=True) as db:
                    collection = db.execute("SELECT collection FROM generations WHERE generation_id = ?", (generation,)).get
                    current = db.execute("SELECT active_version_id FROM sources WHERE file = ?", (name,)).get
                    waiting = db.execute("""SELECT v.version_id FROM versions AS v JOIN sources USING(source_id)
                                            WHERE file = ? AND state = 'prepared'""", (name,)).get
                    self.assertEqual(current, visible)
                    self.assertNotIn(waiting, (None, visible, obsolete))
                    for version in (obsolete, waiting):
                        expected = _expected_payloads(db, generation, version)
                        self.assertGreater(len(expected), pool)
                        self.store.verify_expected(collection, expected, monotonic() + 10)
                competitors = self.store.query(collection, [1.0] + [0.0] * 1023,
                                               [obsolete, visible, waiting], pool, monotonic() + 10,
                                               kind="text", file=name)
                self.assertEqual(len(competitors), pool)
                self.assertTrue(all(item.score > 0.99 and item.payload["version_id"] in (obsolete, waiting)
                                    for item in competitors))
                return waiting

            async def scenario():
                """Завершить обновление, пока запрос удерживает ранее прочитанный снимок."""
                async with httpx2.AsyncClient(timeout=45, trust_env=False) as http:
                    async with Client(streamable_http_client(url, http_client=http), cache=None) as client:
                        filters = {"file": name, "kind": "text", "limit": 1}
                        with patch("mcp_rag_tool.index.upload_entries", pause_after_upload):
                            publisher = asyncio.create_task(asyncio.to_thread(self._index, config, name))
                            in_flight = None
                            try:
                                self.assertTrue(await asyncio.to_thread(points_applied.wait, 12))
                                waiting = await asyncio.to_thread(verify_competitors)
                                pending = await _call(client, "rag_search", {"query": "Before commit", **filters})
                                (previous,) = pending["matches"]
                                self.assertEqual(previous["version_id"], visible)
                                self.assertIn(_ACTIVE_TEXT, previous["excerpt"])

                                in_flight = asyncio.create_task(_call(
                                    client, "rag_search", {"query": _SNAPSHOT_QUERY, **filters},
                                ))
                                async with asyncio.timeout(12):
                                    while not (config.state_dir / "search-ready").exists():
                                        if in_flight.done():
                                            self.fail(f"Search returned before the snapshot barrier: {in_flight.result()}")
                                        await asyncio.sleep(0.01)
                                can_publish.set()
                                self.assertEqual((await publisher)["active_version_id"], waiting)
                                (config.state_dir / "search-resume").touch()
                                self.assertEqual((await in_flight)["matches"], [previous])
                            finally:
                                can_publish.set()
                                (config.state_dir / "search-resume").touch()
                                if in_flight is not None and not in_flight.done():
                                    await in_flight
                                await publisher
                        after = await _call(client, "rag_search", {"query": "After commit", **filters})
                        (current,) = after["matches"]
                        self.assertEqual(current["version_id"], waiting)
                        self.assertIn(_PENDING_TEXT, current["excerpt"])
                        history = await _call(client, "rag_get", {"id": previous["id"]})
                        self.assertEqual(history["version_id"], visible)

            asyncio.run(scenario())

    def test_search_returns_one_best_part_per_table(self) -> None:
        """Выбрать позднюю ячейку и применить лимит к уникальным материалам таблиц."""
        with self._corpus() as (config, generation, url):
            name = "measurements.md"
            rows = [f"| Standard observation {index:02d} | {'stable reading ' * 6} |" for index in range(1, 26)]
            rows.append(f"| Final calibration | {_TABLE_VALUE} kPa |")
            primary = "\n".join([f"| {_TABLE_HEADER} | Pressure |", "| --- | --- |", *rows])
            other = "| SERIES_BETA | Pressure |\n| --- | --- |\n| Reference | 19 kPa |"
            (config.source_root / name).write_text(primary + "\n\n" + other + "\n", encoding="utf-8")
            version = self._index(config, name)["active_version_id"]
            with open_store(config.state_dir, readonly=True) as db:
                expected = _expected_payloads(db, generation, version)
                disputed = db.execute(
                    """SELECT e.material_id, e.location FROM search_entries AS e
                       WHERE e.version_id = ? AND e.text LIKE ?""", (version, f"%{_TABLE_VALUE} kPa%"),
                ).fetchall()
                (material, location), = disputed
                self.assertGreater(sum(item["material_id"] == material for item in expected.values()), 2)

            async def scenario():
                """Найти целевую часть и открыть структуру соответствующей таблицы по ID."""
                async with httpx2.AsyncClient(timeout=25, trust_env=False) as http:
                    async with Client(streamable_http_client(url, http_client=http), cache=None) as client:
                        args = {"query": f"Найди измерение {_TABLE_VALUE} кПа", "kind": "table", "file": name}
                        response = await _call(client, "rag_search", {**args, "limit": 2})
                        first, second = response["matches"]
                        self.assertEqual(first["id"], material)
                        self.assertEqual(first["table_part"], json.loads(location))
                        self.assertEqual(first["table_part"]["row_start"], 25)
                        self.assertIn(f"{_TABLE_VALUE} kPa", first["excerpt"])
                        self.assertNotEqual(first["id"], second["id"])
                        limited = await _call(client, "rag_search", {**args, "limit": 1})
                        self.assertEqual(limited["matches"], [first])
                        metadata = await _call(client, "rag_get", {"id": first["id"]})
                        (entry,) = [item for item in metadata["representations"] if item["role"] == "structured"]
                        content = await _call(client, "rag_get", {
                            "id": first["id"], "view": "content", "representation_id": entry["representation_id"],
                        })
                        cells = json.loads(b64decode(content["data_base64"]))["cells"]
                        self.assertNotIn(_TABLE_VALUE, primary.splitlines()[0])
                        self.assertEqual(cells[-1]["text"], f"{_TABLE_VALUE} kPa")

            asyncio.run(scenario())

    def test_search_keeps_twenty_unicode_hits_within_wire_budget(self) -> None:
        """Нагрузить реальный канал исполнителя длинными экранируемыми метаданными."""
        with self._corpus(pool_limit=512) as (config, _, url):
            name = "budget.ui"
            (config.source_root / name).write_text("<ui/>", encoding="utf-8")
            text = "𐍈" * 2300
            code = {
                "language": "qt-ui", "symbol_kind": "widget", "symbol_name": "𐍈" * 1200,
                "scope": "💫" * 1000, "signature": "💫" * 1000,
            }
            # Готовые материалы приближают каждую запись к 40 КиБ. Их
            # векторы и BLOB записываются обычным протоколом импорта.
            locations = {
                str(uuid4()): {"start_line": line, "end_line": line, "start_byte": line - 1, "end_byte": line}
                for line in range(1, 21)
            }
            materials = [Material("code", location, text, (Representation.text(text),), code=code, symbol_id=symbol)
                         for symbol, location in locations.items()]
            with patch("mcp_rag_tool.index._extract", return_value=materials):
                version = self._index(config, name)["active_version_id"]

            async def scenario():
                """Сверить реальные поля, ASCII-экранирование и неизменённые полные метаданные."""
                async with httpx2.AsyncClient(timeout=30, trust_env=False) as http:
                    async with Client(streamable_http_client(url, http_client=http), cache=None) as client:
                        response = await client.call_tool(
                            "rag_search", {"query": "Widget", "kind": "code", "file": name, "limit": 20},
                        )
                        self.assertFalse(response.is_error, response.content)
                        result = response.structured_content
                        self.assertEqual(json.loads(response.content[0].text), result)
                        self.assertIn(r"\ud800\udf48", response.content[0].text)
                        data = encode_message({"result": result})
                        self.assertGreater(len(data), 780 * 1024)
                        self.assertLessEqual(len(data), 1024 * 1024)
                        matches = result["matches"]
                        self.assertEqual(len(matches), 20)
                        self.assertEqual(len({item["id"] for item in matches}), 20)
                        self.assertEqual({item["symbol_id"]: item["location"] for item in matches}, locations)
                        for item in matches:
                            self.assertEqual((item["version_id"], item["file"], item["kind"]), (version, name, "code"))
                            self.assertLessEqual(len(encode_message({"result": item})), 40 * 1024)
                            self.assertTrue(item["excerpt_truncated"])
                            self.assertEqual(item["excerpt"], text[:2000])
                            self.assertEqual(set(item["truncated_fields"]), {"excerpt", "signature", "scope"})
                        full = await _call(client, "rag_get", {"id": matches[0]["id"], "view": "full_metadata"})
                        metadata = json.loads(b64decode(full["data_base64"]))
                        self.assertEqual(metadata["truncated_fields"], [])
                        self.assertEqual({key: metadata[key] for key in code}, code)
                        default = await _call(client, "rag_search", {"query": "Widget", "kind": "code", "file": name})
                        self.assertEqual(len(default["matches"]), 5)

            asyncio.run(scenario())


@unittest.skipUnless(os.environ.get("MCP_RAG_PROBE_LLAMA") and os.environ.get("MCP_RAG_PROBE_QDRANT"),
                     "требуются локальные бинарники и модели")
class RagMcpTests(QdrantFixture):
    """Пройти публичные инструменты в контрактах с обоими и одним правом."""

    @unittest.skipUnless(os.environ.get("MCP_RAG_PROBE_PDF") == "1", "требуется локальный разбор PDF")
    def test_search_pdf_materials_can_be_verified_by_id(self) -> None:
        """Найти формулы, рисунки и OCR-данные T017 через настоящие модели MCP."""
        from PIL import Image

        from mcp_rag_tool.acceptance import _formula_key
        from test_documents import scientific_pdf

        documents = json.loads((_FIXTURES / "documents.json").read_text(encoding="utf-8"))
        formula = documents["formula_layout"]
        hybrid = documents["hybrid_pdf"]
        bundle = Path(os.environ["MCP_RAG_PROBE_LLAMA"]).resolve()
        models = Path(os.environ.get("MCP_RAG_PROBE_MODELS_ROOT", bundle / "models")).resolve()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with ExitStack() as reserved:
                sockets = [reserved.enter_context(socket.socket()) for _ in ROLES]
                for sock in sockets:
                    sock.bind(("127.0.0.1", 0))
                endpoints = [f"http://127.0.0.1:{sock.getsockname()[1]}" for sock in sockets]
            rag, config = _write_search_config(root, self.store.config, models, endpoints)
            source = config.source_root
            formula_name, hybrid_name, article_name = "formulas.pdf", "hybrid-probe.pdf", "scientific.pdf"
            with Image.open(_FIXTURES / formula["file"]) as specimen:
                specimen.convert("RGB").save(source / formula_name, format="PDF", resolution=144, quality=100)
            (source / hybrid_name).write_bytes((_FIXTURES / hybrid_name).read_bytes())
            (source / article_name).write_bytes(scientific_pdf())

            async def read_match(client: Client, match: dict) -> dict:
                """Сопоставить результат поиска с исходным номером страницы и полным описанием."""
                metadata = await _call(client, "rag_get", {"id": match["id"]})
                self.assertEqual(set(match["location"]), {"page"})
                self.assertEqual(set(metadata["location"]), {"page"})
                for key in ("id", "source_id", "version_id", "file", "kind", "location"):
                    self.assertEqual(metadata[key], match[key])
                return metadata

            async def read_representation(client: Client, metadata: dict, role: str) -> bytes:
                """Получить представление из результатов rag_get и сверить его хеш."""
                (entry,) = [item for item in metadata["representations"] if item["role"] == role]
                part = await _call(client, "rag_get", {
                    "id": metadata["id"], "view": "content", "representation_id": entry["representation_id"],
                })
                data = b64decode(part["data_base64"], validate=True)
                self.assertIsNone(part["next_offset"])
                self.assertEqual((sha256(data).hexdigest(), len(data)), (entry["sha256"], entry["size"]))
                return data

            async def scenario(url: str):
                """Проверить факты только после реального отбора Qdrant и реранкинга."""
                async with httpx2.AsyncClient(timeout=245, trust_env=False) as http:
                    async with Client(streamable_http_client(url, http_client=http), cache=None) as client:
                        versions = {}
                        for name in (formula_name, hybrid_name, article_name):
                            report = await _call(client, "rag_index", {"file": name})
                            versions[name] = report["active_version_id"]
                            self.assertIsNotNone(versions[name])

                        formulas = await _call(client, "rag_search", {
                            "query": "Find the square root for distance and the definite integral.",
                            "kind": "formula", "file": formula_name, "limit": 2,
                        })
                        matches = formulas["matches"]
                        self.assertEqual(len(matches), 2)
                        self.assertEqual(len({item["id"] for item in matches}), 2)
                        placements = set()
                        for item in matches:
                            self.assertEqual((item["kind"], item["file"], item["version_id"]),
                                             ("formula", formula_name, versions[formula_name]))
                            self.assertEqual(item["location"], {"page": 1})
                            metadata = await read_match(client, item)
                            placement = metadata["placement"]
                            placements.add(placement)
                            structure = json.loads(await read_representation(client, metadata, "structured"))
                            expected = _formula_key(formula[f"{placement}_latex"])
                            self.assertEqual(structure["placement"], placement)
                            self.assertEqual(_formula_key(structure["latex"]), expected)
                            for description in (item["excerpt"], metadata["description"]):
                                self.assertIn(expected, _formula_key(description))
                        self.assertEqual(placements, {"inline", "display"})

                        scan_page = {"page": hybrid["scan_page"]}
                        scanned = await _call(client, "rag_search", {
                            "query": hybrid["scan_phrase"], "kind": "text", "file": hybrid_name, "limit": 2,
                        })
                        (phrase,) = [item for item in scanned["matches"]
                                     if item["location"] == scan_page and hybrid["scan_phrase"] in item["excerpt"]]
                        self.assertEqual((phrase["kind"], phrase["file"], phrase["version_id"]),
                                         ("text", hybrid_name, versions[hybrid_name]))
                        metadata = await read_match(client, phrase)
                        raw = await read_representation(client, metadata, "text")
                        self.assertIn(hybrid["scan_phrase"], raw.decode())

                        table = await _call(client, "rag_search", {
                            "query": "Find the tabular measurement whose area is 42.",
                            "kind": "table", "file": hybrid_name, "limit": 2,
                        })
                        (area,) = table["matches"]
                        self.assertEqual((area["kind"], area["file"], area["version_id"]),
                                         ("table", hybrid_name, versions[hybrid_name]))
                        self.assertEqual(area["location"], scan_page)
                        self.assertIn("42", area["excerpt"])
                        metadata = await read_match(client, area)
                        self.assertIn("42", metadata["description"])
                        structure = json.loads(await read_representation(client, metadata, "structured"))
                        cells = [[cell["row_start"] - 1, cell["column_start"] - 1, cell["column_end"], cell["text"]]
                                 for cell in structure["cells"]]
                        self.assertEqual(cells, hybrid["scan_cells"])
                        self.assertNotIn("42", cells[0][-1])

                        figures = await _call(client, "rag_search", {
                            "query": "Find the drawing with a blue circle and a rightward arrow.",
                            "kind": "image", "file": article_name, "limit": 2,
                        })
                        self.assertEqual(len(figures["matches"]), 2)
                        (drawing,) = [item for item in figures["matches"]
                                      if all(word in item["excerpt"].casefold() for word in ("blue", "circle"))]
                        self.assertEqual(drawing["location"], {"page": 1})
                        metadata = await read_match(client, drawing)
                        self.assertIn("blue", metadata["description"].casefold())
                        # Цвет проверяется по исходным RGB-пикселям, сохранённым в T017.
                        png = await read_representation(client, metadata, "original")
                        with Image.open(BytesIO(png)) as bitmap:
                            self.assertEqual(list(bitmap.convert("RGB").getpixel((56, 50))),
                                             documents["scientific_pdf"]["raster_pixel"])

            runtime = config.inference.runtime_dir
            try:
                launch(config, bundle, "cpu", endpoints[3])
                # Поиск PDF не вызывает Writer. Контроль изоляции Office
                # выполняется в отдельной группе T017.
                with patch("mcp_rag_tool.check.probe_office"):
                    preflight(config, "cpu", endpoints[3])
                init_corpus(config, monotonic() + 25)
                with _server(_write_search_host(root, _MANIFEST), rag) as url:
                    asyncio.run(scenario(url))
            finally:
                if runtime.is_dir():
                    stop(runtime)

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
            code_fixtures = {entry["path"]: entry for entry in json.loads(
                (fixtures / "code.json").read_text(encoding="utf-8"),
            )["files"]}
            for filename in ("model.py", "runtime.c"):
                (source / filename).write_text(code_fixtures[filename]["source"], encoding="utf-8")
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
                        tools = {item.name: item for item in (await client.list_tools()).tools}
                        self.assertTrue({"rag_index", "rag_search", "rag_get", "demo_echo"} <= tools.keys())
                        manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
                        search_schema = next(tool["input_schema"] for tool in manifest_data["tools"]
                                             if tool["name"] == "rag_search")
                        self.assertEqual(tools["rag_search"].model_dump(by_alias=True)["inputSchema"], search_schema)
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
                        methods = {}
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
                                location = first["location"]
                                self.assertEqual(location["start_line"], first_line)
                                self.assertEqual(location["end_line"], first_line + int(scope is not None))
                                control = code_fixtures[filename]
                                self.assertIn([first["language"], first["symbol_kind"], first["symbol_name"], first_line],
                                              control["expected"])
                                expected = control["source"].encode()[location["start_byte"]:location["end_byte"]]
                                self.assertEqual(first["excerpt"], expected.decode())
                                metadata = await _call(client, "rag_get", {"id": first["id"]})
                                for key in ("symbol_id", "location", "language", "symbol_kind", "symbol_name", "signature"):
                                    self.assertEqual(metadata[key], first[key])
                                (entry,) = metadata["representations"]
                                content = await _call(client, "rag_get", {
                                    "id": first["id"], "view": "content", "representation_id": entry["representation_id"],
                                })
                                self.assertEqual(b64decode(content["data_base64"]), expected)
                                if scope is not None:
                                    methods[scope] = first["symbol_id"]
                        self.assertEqual(set(methods), {"Width", "Length"})
                        self.assertNotEqual(methods["Width"], methods["Length"])

                        empty = await client.call_tool("rag_search", {"query": "WINDOW_SIZE", "file": "runtime.c",
                                                                      "kind": "formula"})
                        self.assertFalse(empty.is_error, empty.content)
                        self.assertEqual(empty.structured_content, {"matches": []})
                        invalid_schema = (
                            {}, {"query": 42}, {"query": ""}, {"query": "x" * 1001},
                            {"query": "WINDOW_SIZE", "limit": 0}, {"query": "WINDOW_SIZE", "limit": 21},
                            {"query": "WINDOW_SIZE", "min_score": 2}, {"query": "WINDOW_SIZE", "kind": "source"},
                            {"query": "WINDOW_SIZE", "unexpected": True},
                        )
                        for invalid in invalid_schema:
                            result = await client.call_tool("rag_search", invalid)
                            self.assertTrue(result.is_error, invalid)
                            self.assertEqual(result.content[0].text, "Invalid tool arguments")
                        for invalid in ({"query": " "}, {"query": "window\x00size"},
                                        {"query": "WINDOW_SIZE", "file": "../runtime.c"}):
                            result = await client.call_tool("rag_search", invalid)
                            self.assertTrue(result.is_error, invalid)
                            self.assertEqual(result.content[0].text, "Tool handler failed")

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
                            self.assertEqual(error.content[0].text, "Tool permission denied")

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
                        if allowed:
                            self.assertTrue(found.structured_content["matches"])
                        else:
                            self.assertEqual(found.content[0].text, "Tool permission denied")

            async def check_rebuilt(url: str) -> None:
                """Найти материал в перестроенном поколении после удаления файла."""
                async with httpx2.AsyncClient(timeout=80, trust_env=False) as http:
                    async with Client(streamable_http_client(url, http_client=http)) as client:
                        result = await client.call_tool("rag_search", {
                            "query": "Как вычисляется площадь?", "file": "sample.txt",
                        })
                        self.assertFalse(result.is_error, result.content)
                        self.assertIn("42", result.structured_content["matches"][0]["excerpt"])

            private_query = "PRIVATE-RAG-FAILURE-QUERY площадь"
            private_result = "PRIVATE-RAG-DEMO-RESULT"

            async def unavailable_search_keeps_reading(
                url: str, material: str, *, stage: str | None = None, code: str | None = None,
            ) -> None:
                """Отклонить поиск без согласованного профиля и оставить доступ к историческому ID."""
                async with httpx2.AsyncClient(timeout=80, trust_env=False) as http:
                    async with Client(streamable_http_client(url, http_client=http)) as client:
                        result = await client.call_tool("rag_search", {"query": private_query})
                        self.assertTrue(result.is_error, result.content)
                        self.assertEqual(result.content[0].text, "Tool handler failed")
                        if stage is not None:
                            event = json.loads(config.diagnostics_path.read_text(encoding="utf-8").splitlines()[-1])
                            self.assertEqual((event["operation"], event["stage"], event["code"]), ("rag_search", stage, code))
                        result = await client.call_tool("rag_get", {"id": material})
                        self.assertFalse(result.is_error, result.content)
                        names = {item.name for item in (await client.list_tools()).tools}
                        self.assertTrue({"rag_index", "rag_search", "rag_get", "demo_echo"} <= names)
                        echo = await client.call_tool("demo_echo", {"text": private_result})
                        self.assertFalse(echo.is_error, echo.content)
                        self.assertIn(private_result, json.dumps(echo.structured_content))

            async def check_reranker_failure(url: str, material: str) -> None:
                """Отклонить непустой реранкинг и сохранить индексацию при отказе реранкера."""
                from acceptance import _assert_unavailable_reranker

                await unavailable_search_keeps_reading(url, material, stage="reranking", code="reranking_failed")
                async with httpx2.AsyncClient(timeout=80, trust_env=False) as http:
                    async with Client(streamable_http_client(url, http_client=http)) as client:
                        (source / "unranked.txt").write_text("Этот источник добавлен без реранкера.")
                        indexed = await client.call_tool("rag_index", {"file": "unranked.txt"})
                        self.assertFalse(indexed.is_error, indexed.content)
                        self.assertEqual(indexed.structured_content["status"], "published")
                        empty = await client.call_tool("rag_search", {"query": "площадь", "file": "missing.txt"})
                        self.assertFalse(empty.is_error, empty.content)
                        self.assertEqual(empty.structured_content, {"matches": []})
                        await _assert_unavailable_reranker(client, "unranked.txt")

            def terminate_role(record: dict, role: str) -> None:
                """Остановить только проверяемую роль и дождаться освобождения её сокета."""
                descriptor = os.pidfd_open(record["roles"][role]["pid"])
                try:
                    signal.pidfd_send_signal(descriptor, signal.SIGTERM)
                    self.assertTrue(select([descriptor], [], [], 5)[0])
                finally:
                    os.close(descriptor)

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
                failure_log = root / "failure-checks-core.jsonl"
                with _server(both, rag, log=failure_log) as url:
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
                    terminate_role(running, "embedding")
                    asyncio.run(unavailable_search_keeps_reading(
                        url, material, stage="embedding", code="embedding_failed",
                    ))
                    stop(runtime)
                    running = launch(updated, bundle, "cpu", endpoints[3])
                    with patch("mcp_rag_tool.check.probe_office"):
                        restored = preflight(updated, "cpu", endpoints[3])
                    self.assertEqual(restored["profile_id"], proof["profile_id"])
                    self.assertNotEqual(restored["runtime_id"], proof["runtime_id"])
                    asyncio.run(check_rebuilt(url))

                    # Отказ reranker сохраняет штатный импорт. Перед проверкой
                    # Qdrant поднимаем его снова, чтобы видеть именно отказ БД.
                    terminate_role(running, "reranker")
                    asyncio.run(check_reranker_failure(url, material))
                    stop(runtime)
                    launch(updated, bundle, "cpu", endpoints[3])
                    with patch("mcp_rag_tool.check.probe_office"):
                        preflight(updated, "cpu", endpoints[3])
                    self._stop(self.qdrant_process)
                    asyncio.run(unavailable_search_keeps_reading(url, material, stage="qdrant", code="qdrant_failed"))
                for path in (failure_log, config.diagnostics_path):
                    diagnostics = path.read_text(encoding="utf-8")
                    self.assertNotIn(private_query.split()[0], diagnostics)
                    self.assertNotIn(private_result, diagnostics)
                    self.assertNotIn("runtime_process_mismatch", diagnostics)
                core_events = [json.loads(line) for line in failure_log.read_text(encoding="utf-8").splitlines()]
                failed_searches = [event for event in core_events
                                   if event.get("tool") == "rag_search" and event["code"] == "handler_error"]
                self.assertGreaterEqual(len(failed_searches), 3)
            finally:
                stop(runtime)
