"""Семантические эталоны дерева исходников и исходных байтов."""

import json
from pathlib import Path
import unittest
from uuid import UUID, uuid5

from mcp_rag_tool.extract.code import extract_code


_DATA = json.loads((Path(__file__).parent / "fixtures" / "code.json").read_text(encoding="utf-8"))
_VERSION = UUID("3cd8925c-7cc8-4c2f-927d-a8d39ec5f694")


class CodeExtractionTests(unittest.TestCase):
    """Проверить конструкции, вложенный контекст и устойчивость символов."""

    def test_controls_in_all_languages(self) -> None:
        """Сверить тип, имя и строку каждой размеченной конструкции."""
        for sample in _DATA["files"]:
            with self.subTest(path=sample["path"]):
                original = sample["source"].encode()
                materials = extract_code(sample["path"], original, str(_VERSION),
                                         header_map=(("legacy/**/*.h", "c"),))
                found = [
                    [item.code["language"], item.code["symbol_kind"], item.code.get("symbol_name", ""),
                     item.location["start_line"]]
                    for item in materials
                ]
                for expected in sample["expected"]:
                    self.assertIn(expected, found)
                for item in materials:
                    start, end = item.location["start_byte"], item.location["end_byte"]
                    self.assertEqual(original[start:end].decode(), item.text)
                if sample["path"] == "model.py":
                    methods = [item for item in materials if item.code.get("symbol_name") == "compute"]
                    self.assertEqual([item.code["scope"] for item in methods], _DATA["scopes"])
                    self.assertTrue(all(item.text.startswith("    def ") for item in methods))

    def test_long_overloads_keep_one_id_per_declaration(self) -> None:
        """Сохранить отдельный UUIDv5 каждой перегрузки и исходные отступы её частей."""
        sample = _DATA["overloads"]
        raw = sample["source"].encode()
        materials = extract_code(sample["path"], raw, str(_VERSION), max_bytes=64)
        overloads = [item for item in materials if item.code.get("symbol_name") == "total"]
        self.assertGreater(len(overloads), 2)
        for number, item in enumerate(overloads):
            start, end = item.location["start_byte"], item.location["end_byte"]
            self.assertEqual(raw[start:end].decode(), item.text, number)
        by_id = {}
        for item in overloads:
            by_id.setdefault(item.symbol_id, []).append(item)
        self.assertEqual(len(by_id), 2)
        for symbol_id, parts in by_id.items():
            self.assertGreaterEqual(len(parts), 2)
            start = parts[0].location["start_byte"]
            end = parts[-1].location["end_byte"]
            declaration = json.dumps(["cpp", "function_definition", start, end], separators=(",", ":"))
            self.assertEqual(symbol_id, str(uuid5(_VERSION, declaration)))
        self.assertEqual([parts[0].location["start_line"] for parts in by_id.values()], sample["expected_start_lines"])

    def test_syntax_error_does_not_erase_adjacent_function(self) -> None:
        """Изолировать повреждённый фрагмент и сохранить метаданные рабочей функции."""
        sample = _DATA["damage"]
        materials = extract_code(sample["path"], sample["source"].encode(), str(_VERSION))
        fallback = [item for item in materials if item.code["text_fallback"]]
        self.assertTrue(any("broken" in item.text and item.symbol_id is None for item in fallback))
        (function,) = [item for item in materials if item.code.get("symbol_name") == "valid"]
        self.assertEqual(function.location["start_line"], sample["valid_start_line"])
        self.assertFalse(function.code["text_fallback"])
