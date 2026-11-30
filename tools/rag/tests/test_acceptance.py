"""Проверки воспроизводимости нагрузки и сверки подготовленного индекса."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mcp_rag_tool.acceptance import _confirmed_load, _read_fixture, _trace_search, _write_load, acceptance_report
from mcp_rag_tool.admin import init_corpus
from mcp_rag_tool.config import ExtractConfig, InferenceConfig, Limits, QdrantConfig, RagConfig
from mcp_rag_tool.extract.markdown import extract_markdown
from mcp_rag_tool.index import index_file
from mcp_rag_tool.qdrant_store import QdrantError
from mcp_rag_tool.sqlite_store import open_store
from mcp_rag_tool.tools import rag_search
from test_publication import _DeterministicInference
from test_qdrant_store import QdrantFixture


_FIXTURES = Path(__file__).parent / "fixtures"


class LoadGeneratorTests(unittest.TestCase):
    """Сверить сырой корпус с эталонами и получить нужное число материалов."""

    def test_manifest_generates_10000_markdown_materials(self) -> None:
        """Пропустить все сгенерированные файлы через рабочий экстрактор Markdown."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _read_fixture(_FIXTURES, "load-corpus.json")
            files = _write_load(root, manifest)
            self.assertEqual(len(files), 100)
            materials = [
                item.text for file in files for item in extract_markdown(file, (root / file).read_bytes(), {})
            ]
            self.assertEqual(len(materials), 10000)
            self.assertEqual(len(set(materials)), 10000)

    def test_acceptance_records_grouped_mcp_failure(self) -> None:
        """Записать итог при ошибке внутри группы задач транспорта MCP."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            url = "http://127.0.0.1:8920"
            config = RagConfig(root, root, root / "log", QdrantConfig(url, root / "key"),
                               InferenceConfig(url, url, url, _FIXTURES / "artifacts.lock.json", root / "runtime"),
                               ExtractConfig(root, root, root, root, ()), Limits())
            fingerprint = SimpleNamespace(profile_id="profile", runtime_id="run", runtime_sha256="digest")
            failure = ExceptionGroup("MCP task group", [RuntimeError("control operation failed")])
            report = root / "acceptance.json"
            with (patch("mcp_rag_tool.acceptance.verify_attestation", return_value=fingerprint),
                  patch("mcp_rag_tool.acceptance.read_private_json", return_value=({"target": "cpu"}, "digest")),
                  patch("mcp_rag_tool.acceptance.check_runtime_config"),
                  patch("mcp_rag_tool.acceptance._client_flow", side_effect=failure)):
                self.assertFalse(acceptance_report(config, url + "/mcp", url, _FIXTURES, "cpu", report))
            outcome = json.loads(report.read_text(encoding="utf-8"))
            self.assertFalse(outcome["passed"])
            self.assertEqual(outcome["failure"], "acceptance_stage_failed")


class AcceptanceIndexTests(QdrantFixture):
    """Подтвердить, что приёмка наблюдает настоящие точки и стадии поиска."""

    def test_load_verifies_qdrant_points_and_records_search_trace(self) -> None:
        """Найти опубликованные материалы и обнаружить удалённую физическую точку."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "state"
            state.mkdir(mode=0o700)
            source = root / "sample"
            source.mkdir()
            (source / "controls.md").write_text("Контроль нагрузки.\n\nВторая запись.\n", encoding="utf-8")
            config = RagConfig(root, state, root / "log", self.store.config,
                               InferenceConfig(self.url, self.url, self.url, _FIXTURES / "artifacts.lock.json",
                                               state / "runtime"),
                               ExtractConfig(root, root, root, root, ()), Limits())
            with patch("mcp_rag_tool.admin.AttestedInference", _DeterministicInference):
                generation = init_corpus(config, monotonic() + 10)["generation_id"]
            with patch("mcp_rag_tool.index.AttestedInference", _DeterministicInference):
                result = index_file(config, "sample/controls.md", "normal", True, monotonic() + 10)
            self.assertEqual(result["status"], "published")
            self.assertEqual(_confirmed_load(config, source.name), {
                "active_files": 1, "unique_materials": 2, "confirmed_points": 2, "generation_id": generation,
            })
            with patch("mcp_rag_tool.inference.AttestedInference", _DeterministicInference):
                trace = _trace_search(config, {"query": "Контроль нагрузки", "limit": 1})
            self.assertGreater(trace["vector_seconds"], 0)
            self.assertGreaterEqual(trace["rerank_seconds"], 0)
            self.assertEqual(trace["pool_size"], 2)
            self.assertEqual(len(trace["candidates"]), 2)
            first = trace["candidates"][0]
            self.assertEqual(trace["final"], [{"id": first["id"], "score": first["rerank_score"], "vector_rank": 1}])
            second = trace["candidates"][1]
            with open_store(state, readonly=True) as db:
                collection = db.execute("SELECT collection FROM generations").get
                promoted_text = db.execute("SELECT text FROM search_entries WHERE material_id = ?", (second["id"],)).get

            def prefer_second(inference, query: str, texts: list[str], deadline: float) -> list[float]:
                """Повысить второй материал из реального пула и проверить применение порога."""
                return [0.75 if text == promoted_text else 0.25 for text in texts]

            threshold_config = replace(config, limits=replace(config.limits, default_min_score=0.8))
            context = SimpleNamespace(grants={"rag.read"})
            arguments = {"query": "Контроль нагрузки", "limit": 1}
            with (patch("mcp_rag_tool.tools.load_config", return_value=threshold_config),
                  patch("mcp_rag_tool.inference.AttestedInference", _DeterministicInference),
                  patch.object(_DeterministicInference, "rerank", prefer_second)):
                self.assertEqual(rag_search(arguments, context), {"matches": []})
                overridden = {**arguments, "min_score": 0.75}
                (found,) = rag_search(overridden, context)["matches"]
                self.assertEqual(found["id"], second["id"])
                trace = _trace_search(threshold_config, overridden)
                self.assertEqual(trace["final"], [{"id": second["id"], "score": 0.75, "vector_rank": 2}])

            self.store.delete_points(collection, [first["point_id"]], monotonic() + 10)
            with self.assertRaisesRegex(QdrantError, "qdrant_expected_points"):
                _confirmed_load(config, source.name)
