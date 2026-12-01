"""Проверки выбора данных и отсечения неполных групп офлайн-приёмки."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mcp_rag_tool.acceptance_suites import run_cpu_suites
from mcp_rag_tool.model_runtime import RuntimeErrorCode


class InstalledAcceptanceSuitesTests(unittest.TestCase):
    """Запустить проверенный сценарий отдельным процессом с данными оператора."""

    def test_runs_verified_suite_with_selected_fixtures(self) -> None:
        """Передать выбранные fixtures и считать пропущенную проверку провалом."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle"
            scripts = bundle / "acceptance-tests"
            scripts.mkdir(parents=True)
            fixtures = root / "selected"
            fixtures.mkdir()
            (fixtures / "example.txt").write_text("selected", encoding="utf-8")
            source = scripts / "test_installed_probe.py"
            source.write_text(
                '''import os
from pathlib import Path
import unittest

class FixtureProbe(unittest.TestCase):
    def test_selected_fixture(self):
        """Прочитать выбранный эталон в дочерней проверке."""
        chosen = Path(__file__).parent / "fixtures" / "example.txt"
        self.assertEqual(chosen.read_text(encoding="utf-8"), "selected")
        self.assertNotIn("MCP_RAG_CONFIG", os.environ)

class SkippedProbe(unittest.TestCase):
    @unittest.skip("control skip")
    def test_skipped(self):
        """Сымитировать отсутствующую предпосылку проверки."""
        pass
''', encoding="utf-8",
            )
            checksum = sha256(source.read_bytes()).hexdigest()
            (bundle / "SHA256SUMS").write_text(
                f"{checksum}  acceptance-tests/{source.name}\n", encoding="utf-8",
            )
            groups = (
                (("first",), ("test_installed_probe.FixtureProbe",)),
                (("second",), ("test_installed_probe.SkippedProbe",)),
            )
            with (patch("mcp_rag_tool.acceptance_suites._SUITES", groups),
                  patch.dict("os.environ", {"MCP_RAG_CONFIG": "/main/corpus.toml"})):
                checks, report = run_cpu_suites(bundle, fixtures)
            self.assertEqual(checks, {"first": True, "second": False})
            self.assertEqual([(row["status"], row["tests"]) for row in report], [("passed", 1), ("skipped", 1)])

            source.write_text("# changed\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeErrorCode, "acceptance_tests_digest"):
                run_cpu_suites(bundle, fixtures)
