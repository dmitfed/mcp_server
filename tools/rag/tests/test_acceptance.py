"""Проверки воспроизводимости нагрузки и сверки подготовленного индекса."""

import asyncio
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from mcp_rag_tool.acceptance import (
    _confirmed_load, _matches_reference, _measure_promotion, _read_fixture, _trace_is_consistent, _trace_search,
    _write_load, acceptance_report,
)
from mcp_rag_tool.admin import init_corpus
from mcp_rag_tool.config import ExtractConfig, InferenceConfig, Limits, QdrantConfig, RagConfig
from mcp_rag_tool.extract.markdown import extract_markdown
from mcp_rag_tool.index import index_file
from mcp_rag_tool.model_runtime import RuntimeErrorCode
from mcp_rag_tool.qdrant_store import QdrantError
from mcp_rag_tool.sqlite_store import open_store
from mcp_rag_tool.tools import rag_search
from test_publication import _DeterministicInference
from test_qdrant_store import QdrantFixture


_FIXTURES = Path(__file__).parent / "fixtures"


class RelevanceEvidenceTests(unittest.TestCase):
    """Проверить сопоставление точного локатора и проверку записанного порядка."""

    def test_reference_requires_exact_location_and_symbol(self) -> None:
        """Различить два фрагмента того же файла и одноимённые символы."""
        relevance = _read_fixture(_FIXTURES, "relevance.json")
        probe = next(item for item in relevance["queries"] if item["file"] == "model.py")
        target = {"file": "run/model.py", "kind": "code", "location": probe["location"],
                  "scope": "Width", "symbol_name": "compute"}
        self.assertTrue(_matches_reference(target, "run", probe))
        self.assertFalse(_matches_reference({**target, "scope": "Length"}, "run", probe))
        self.assertFalse(_matches_reference({**target, "location": {"start_line": 8}}, "run", probe))
        self.assertFalse(_matches_reference({**target, "file": "other/model.py"}, "run", probe))

    def test_trace_rejects_missing_or_reordered_evidence(self) -> None:
        """Потребовать позицию каждой точки и итоговую оценку именно этого пула."""
        candidates = [
            {"point_id": "p1", "id": "a", "vector_position": 1, "vector_score": 0.81, "rerank_score": 0.25},
            {"point_id": "p2", "id": "b", "vector_position": 2, "vector_score": 0.51, "rerank_score": 0.75},
        ]
        trace = {"candidates": candidates, "pool_size": 2, "final": [{"id": "b", "score": 0.75, "vector_rank": 2}]}
        self.assertTrue(_trace_is_consistent(trace, limit=1, threshold=0.75))
        self.assertFalse(_trace_is_consistent({**trace, "pool_size": 1}, limit=1, threshold=0.75))
        misplaced = [{**candidates[0], "vector_position": 2}, candidates[1]]
        self.assertFalse(_trace_is_consistent({**trace, "candidates": misplaced}, limit=1, threshold=0.75))
        self.assertFalse(_trace_is_consistent({**trace, "final": []}, limit=1, threshold=0.75))
        invalid_score = [candidates[0], {**candidates[1], "rerank_score": float("nan")}]
        self.assertFalse(_trace_is_consistent({**trace, "candidates": invalid_score}, limit=1, threshold=0))

    def test_promotion_rejects_a_target_already_above_cutoff(self) -> None:
        """Потребовать переход через границу K, даже если результат MCP релевантен."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            probe = {"file": "control.md", "query": "control", "kind": "text", "limit": 1,
                     "location": {"start_line": 1}, "paragraphs": ["control", "another"]}
            target = {"point_id": "p1", "id": "target", "file": f"{root.name}/control.md",
                      "kind": "text", "location": probe["location"], "version_id": "v",
                      "vector_position": 1, "vector_score": 0.8, "rerank_score": 0.75}
            other = {**target, "point_id": "p2", "id": "other", "location": {"start_line": 3},
                     "vector_position": 2, "vector_score": 0.7, "rerank_score": 0.25}
            trace = {"candidates": [target, other], "pool_size": 2,
                     "final": [{"id": "target", "score": 0.75, "vector_rank": 1}]}
            client = SimpleNamespace(call_tool=AsyncMock(side_effect=[
                SimpleNamespace(is_error=False, structured_content={"status": "published", "active_version_id": "v"}),
                SimpleNamespace(is_error=False, structured_content={"matches": [{"id": "target", "score": 0.75}]}),
            ]))
            with patch("mcp_rag_tool.acceptance._trace_search", return_value=trace):
                result = asyncio.run(_measure_promotion(client, None, root, probe))
            self.assertEqual((result["vector_position"], result["final_position"]), (1, 1))
            self.assertFalse(result["passed"])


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

    def test_acceptance_records_rejected_runtime(self) -> None:
        """Сохранить профиль и безопасный код даже при отказе до вызовов MCP."""
        with TemporaryDirectory() as directory:
            report = Path(directory) / "acceptance.json"
            url = "http://127.0.0.1:8920"
            with patch("mcp_rag_tool.acceptance.verify_attestation",
                       side_effect=RuntimeErrorCode("runtime_record_unavailable")):
                self.assertFalse(acceptance_report(None, url + "/mcp", url, _FIXTURES, "cuda132", report))
            outcome = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(outcome["profile"], "cuda132")
            self.assertEqual(outcome["failure_code"], "runtime_record_unavailable")
            self.assertFalse(outcome["passed"])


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
            self.assertEqual(_confirmed_load(config, source.name, publications={"controls.md": result}), {
                "active_files": 1, "unique_materials": 2, "confirmed_points": 2, "generation_id": generation,
            })
            with self.assertRaisesRegex(RuntimeErrorCode, "acceptance_load_publication"):
                _confirmed_load(config, source.name, publications={"different.md": result})
            with patch("mcp_rag_tool.inference.AttestedInference", _DeterministicInference):
                trace = _trace_search(config, {"query": "Контроль нагрузки", "limit": 1})
            self.assertGreater(trace["vector_seconds"], 0)
            self.assertGreaterEqual(trace["rerank_seconds"], 0)
            self.assertEqual(trace["pool_size"], 2)
            self.assertEqual(len(trace["candidates"]), 2)
            self.assertTrue(_trace_is_consistent(trace, limit=1, threshold=0.0))
            first = trace["candidates"][0]
            self.assertEqual(trace["final"], [{"id": first["id"], "score": first["rerank_score"], "vector_rank": 1}])
            second = trace["candidates"][1]
            with open_store(state, readonly=True) as db:
                collection = db.execute("SELECT collection FROM generations").get
                promoted_text = db.execute("SELECT text FROM search_entries WHERE material_id = ?", (second["id"],)).get

            ordering = _read_fixture(_FIXTURES, "relevance.json")["ordering"]
            low, high = ordering["operator_scores"]

            def prefer_second(inference, query: str, texts: list[str], deadline: float) -> list[float]:
                """Повысить второй материал из реального пула и проверить применение порога."""
                return [high if text == promoted_text else low for text in texts]

            threshold_config = replace(config, limits=replace(
                config.limits, default_min_score=ordering["operator_threshold"],
            ))
            context = SimpleNamespace(grants={"rag.read"})
            arguments = {"query": "Контроль нагрузки", "limit": ordering["limit"]}
            with (patch("mcp_rag_tool.tools.load_config", return_value=threshold_config),
                  patch("mcp_rag_tool.inference.AttestedInference", _DeterministicInference),
                  patch.object(_DeterministicInference, "rerank", prefer_second)):
                self.assertEqual(rag_search(arguments, context), {"matches": []})
                overridden = {**arguments, "min_score": ordering["client_threshold"]}
                (found,) = rag_search(overridden, context)["matches"]
                self.assertEqual(found["id"], second["id"])
                trace = _trace_search(threshold_config, overridden)
                self.assertEqual(trace["final"], [{"id": second["id"], "score": high, "vector_rank": 2}])

            self.store.delete_points(collection, [first["point_id"]], monotonic() + 10)
            with self.assertRaisesRegex(QdrantError, "qdrant_expected_points"):
                _confirmed_load(config, source.name)
