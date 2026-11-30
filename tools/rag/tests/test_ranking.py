"""Контрольные примеры порога и объединения частей одного материала."""

import json
from pathlib import Path
import unittest

from mcp_rag_tool.retrieval import _ranked_response, response_bytes


class RankedResponseTests(unittest.TestCase):
    """Сверить результат при перестановке, равных оценках и границе порога."""

    def test_stable_ties_inclusive_threshold_and_material_deduplication(self) -> None:
        """Применить эталонный порядок, порог и размер итоговой выдачи."""
        data = json.loads((Path(__file__).parent / "fixtures/relevance.json").read_text())["ordering"]
        candidates = [({"id": identity, "excerpt": value, "location": {"page": 1}}, value)
                      for identity, value in (("a", "first"), ("b", "second"))]
        for scores, minimum, expected in (
            (data["ties"], data["threshold"], ["a"]),
            (data["reversal"], 0, ["b"]),
            (data["at_threshold"], data["threshold"], ["a"]),
            (data["all_below_threshold"], data["threshold"], []),
        ):
            with self.subTest(scores=scores):
                response = _ranked_response(candidates, scores, minimum, data["limit"])
                self.assertEqual([item["id"] for item in response["matches"]], expected)
        other_part = ({"id": "a", "excerpt": "лучший фрагмент", "location": {"page": 2}}, "x")
        result = _ranked_response([*candidates, other_part], [0.6, 0.7, 0.8], 0, 1)
        self.assertEqual([(item["id"], item["location"]) for item in result["matches"]], [("a", {"page": 2})])

    def test_escapes_unicode_within_wire_budget(self) -> None:
        """Сократить только предпросмотр, сохранив место и идентификатор символа."""
        value = {
            "id": "material", "location": {"page": 2}, "symbol_id": "symbol",
            "signature": "💫" * 5000, "excerpt": "𐍈" * 6000,
        }
        result = _ranked_response([(value, "entry")], [0.5], 0.5, 1)
        self.assertLessEqual(response_bytes(result["matches"][0]), 40 * 1024)
        match = result["matches"][0]
        self.assertEqual(match["location"], {"page": 2})
        self.assertEqual(match["symbol_id"], "symbol")
        self.assertTrue(match["excerpt_truncated"])
        self.assertEqual(set(match["truncated_fields"]), {"signature", "excerpt"})
