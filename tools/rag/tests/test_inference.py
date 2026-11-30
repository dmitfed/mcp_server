"""Проверка рабочих HTTP-адаптеров на закреплённых ролях llama.cpp."""

from base64 import b64decode
import os
from pathlib import Path
from time import monotonic
import unittest

from acceptance import _artifact, _red_image, _server
from mcp_rag_tool.config import InferenceConfig, load_artifact_lock
from mcp_rag_tool.inference import InferenceClient, profile_from_lock


@unittest.skipUnless(os.environ.get("MCP_RAG_PROBE_LLAMA"), "требуется CPU-комплект llama.cpp")
class InferenceTests(unittest.TestCase):
    """Сверить адаптеры со стабильным профилем и локальными моделями."""

    def setUp(self) -> None:
        """Загрузить доверенную ведомость и сверить бинарник перед пробами."""
        self.bundle = Path(os.environ["MCP_RAG_PROBE_LLAMA"])
        self.lock = Path(__file__).parent / "fixtures" / "artifacts.lock.json"
        self.manifest = load_artifact_lock(self.lock)
        self.profile = profile_from_lock(self.manifest)
        self.files = self.manifest["artifacts"]
        self.binary = _artifact(self.bundle, self.files["llama_cpu"])

    def _config(self, endpoint: str) -> InferenceConfig:
        """Направить одну роль на проверяемый процесс теста."""
        return InferenceConfig(endpoint, endpoint, endpoint, self.lock, Path("/tmp"))

    def test_embedding_probes_and_request_batch(self) -> None:
        """Проверить тот же формат текста для запросов, документов и пакетного режима."""
        profile = self.profile
        flags = ["--embedding", "--pooling", profile.pooling, "--alias", profile.alias,
                 "--ctx-size", str(profile.context_size), "--embd-normalize", str(profile.normalization)]
        checks = self.manifest["checks"]
        with _server(self.binary, _artifact(self.bundle, self.files["embedding"]), flags, threads=4) as url:
            client = InferenceClient(self._config(url), profile)
            deadline = monotonic() + 45
            for probe in checks["embedding"]:
                (vector,) = client.embed([probe["text"]], query=probe["kind"] == "query", deadline=deadline)
                self.assertLessEqual(max(abs(actual - expected) for actual, expected in zip(vector, probe["vector"])),
                                     checks["embedding_abs_tolerance"])
            docs = [probe for probe in checks["embedding"] if probe["kind"] == "document"][:2]
            self.assertEqual(len(docs), 2)
            vectors = client.embed([probe["text"] for probe in docs], query=False, deadline=deadline)
            for vector, probe in zip(vectors, docs):
                self.assertLessEqual(max(abs(actual - expected) for actual, expected in zip(vector, probe["vector"])),
                                     checks["embedding_abs_tolerance"])

    def test_rerank_image_and_chat(self) -> None:
        """Сверить ранжирование пары, текст по локальным пикселям и контрольный ответ чата."""
        checks = self.manifest["checks"]
        with _server(self.binary, _artifact(self.bundle, self.files["reranker"]),
                     ["--reranking", "--ctx-size", "4096"], threads=4) as url:
            client = InferenceClient(self._config(url), self.profile)
            probe = checks["reranker"]
            scores = client.rerank(probe["query"], probe["documents"], monotonic() + 45)
            self.assertEqual(scores.index(max(scores)), probe["expected_first"])
        base = ["--ctx-size", "4096", "--jinja", "--reasoning", "off"]
        flags = base + ["--mmproj", str(_artifact(self.bundle, self.files["projector"])), "--no-mmproj-offload"]
        with _server(self.binary, _artifact(self.bundle, self.files["describe"]), flags, threads=4) as url:
            client = InferenceClient(self._config(url), self.profile)
            result = client.describe("What is the dominant color? Answer with one word.", monotonic() + 45,
                                     image=b64decode(_red_image().partition(",")[2]), max_tokens=24)
            self.assertIn(checks["describe"]["reference_response"].casefold(), result.casefold())
        with _server(self.binary, _artifact(self.bundle, self.files["generator"]), base, threads=4) as url:
            client = InferenceClient(self._config(url), self.profile, generator_url=url)
            result = client.generate("What is 19 + 23? Reply with the number only.", monotonic() + 45)
            self.assertIn(checks["generator"]["reference_response"], result)


class RerankingContractTests(unittest.TestCase):
    """Проверить защиту от неполных оценок и неподтверждённых значений."""

    def test_requires_one_finite_score_per_index(self):
        """Отклонить дубликат, пропущенного кандидата и нечисловую оценку."""
        from unittest.mock import patch

        from mcp_rag_tool.inference import InferenceError

        lock = Path(__file__).parent / "fixtures" / "artifacts.lock.json"
        endpoint = "http://127.0.0.1:1"
        client = InferenceClient(InferenceConfig(endpoint, endpoint, endpoint, lock, Path("/tmp")),
                                 profile_from_lock(load_artifact_lock(lock)))
        for rows in (
            [{"index": 0, "relevance_score": 0.6}],
            [{"index": 0, "relevance_score": 0.6}, {"index": 0, "relevance_score": 0.2}],
            [{"index": 0, "relevance_score": 0.6}, {"index": 1, "relevance_score": float("nan")}],
        ):
            with self.subTest(rows=rows), patch.object(client, "_post", return_value={"results": rows}):
                with self.assertRaises(InferenceError):
                    client.rerank("query", ["a", "b"], monotonic() + 3)
        with patch.object(client, "_post", return_value={"results": [
            {"index": 1, "relevance_score": 0.8}, {"index": 0, "relevance_score": 0.5},
        ]}):
            self.assertEqual(client.rerank("query", ["a", "b"], monotonic() + 3), [0.5, 0.8])

    def test_description_publishes_only_facts_from_table(self):
        """Сохранить значение ячейки при произвольной реплике описателя."""
        from unittest.mock import Mock

        from mcp_rag_tool.extract.material import Material
        from mcp_rag_tool.inference import describe_material

        table = Material("table", {"page": 1}, facts={
            "row_count": 1, "column_count": 1,
            "cells": [{"row_start": 1, "column_start": 1, "text": "42 kPa"}],
        })
        client = Mock()
        client.describe.return_value = "Unexpected inference: 999 atm"
        description = describe_material(client, table, monotonic() + 3)
        self.assertTrue(description.text.startswith("Неоднозначное распознавание. "))
        self.assertIn("42 kPa", description.text)
        self.assertNotIn("999", description.text)
        self.assertEqual(description.issues, ("description_ambiguous",))
