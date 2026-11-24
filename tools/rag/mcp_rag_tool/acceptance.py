"""Сквозная локальная приёмка RAG через MCP SDK и генерацию llama.cpp."""

import asyncio
from base64 import b64decode
from collections import Counter
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import monotonic
from urllib.parse import urlsplit
from uuid import uuid4
from zipfile import ZipFile

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from .config import RagConfig, load_artifact_lock, loopback_origin
from .inference import InferenceClient, profile_from_lock
from .model_runtime import RUNTIME_FILE, RuntimeErrorCode, check_runtime_config, read_private_json, verify_attestation, write_private_json
from .sqlite_store import open_store


def _read_fixture(directory: Path, filename: str) -> dict:
    """Загрузить подготовленный JSON корпуса с проверкой версии формата."""
    with (directory / filename).open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise RuntimeErrorCode("acceptance_fixture")
    return value


def _payload(client_result, operation: str) -> dict:
    """Принять только успешный структурированный ответ настоящего MCP-хоста."""
    if client_result.is_error or not isinstance(client_result.structured_content, dict):
        raise RuntimeErrorCode(f"acceptance_{operation}")
    return client_result.structured_content


def _write_controls(directory: Path, fixtures: Path) -> list[str]:
    """Подготовить контрольные сведения, исходники, таблицу, формулу и рисунок."""
    from PIL import Image, ImageDraw

    sources = {
        "geometry.txt": "The rectangle area experiment yielded 42. Опыт с площадью прямоугольника дал число 42.\n",
        "measurements.md": "# Pressure calibration\n\n| Sample | Pressure (kPa) |\n| --- | --- |\n| Vacuum A | 28 |\n| Vacuum B | 42 |\n",
        "distance.md": "# Euclidean distance\n\nРадиус выводится из координат x и y.\n\n$$\nr=\\sqrt{x^{2}+y^{2}}\n$$\n",
        "diagram.md": "# Diagram\n\n![Blue circle and a right-pointing arrow](diagram.png)\n",
    }
    for record in _read_fixture(fixtures, "code.json")["files"]:
        sources[record["path"]] = record["source"]
    for file, text in sources.items():
        path = directory / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    sample = Image.new("RGB", (520, 270), "#ffffff")
    draw = ImageDraw.Draw(sample)
    draw.ellipse((52, 62, 194, 204), fill="#224fd2")
    draw.line((236, 133, 441, 133), fill="#343434", width=18)
    draw.polygon([(444, 89), (501, 133), (444, 177)], fill="#343434")
    sample.save(directory / "diagram.png")
    docx = _read_fixture(fixtures, "documents.json")["native_docx_parser"]["xml"]
    with ZipFile(directory / "equation.docx", "w") as archive:
        archive.writestr("word/document.xml", docx.encode("utf-8"))
    sources["equation.docx"] = ""
    for filename in ("raster-equation.doc", "hybrid-probe.pdf"):
        shutil.copy2(fixtures / filename, directory / filename)
        sources[filename] = ""
    with Image.open(fixtures / "formula-layout-probe.png") as layout:
        layout.convert("RGB").save(directory / "formula-layout.pdf", format="PDF", resolution=144, quality=100)
    sources["formula-layout.pdf"] = ""
    return list(sources)


def _write_load(directory: Path) -> list[str]:
    """Создать 100 файлов с 100 уникальными абзацами в каждом по стабильному шаблону."""
    load = directory / "load"
    load.mkdir()
    output = []
    for group in range(100):
        name = f"sample-{group:03d}.md"
        blocks = []
        for row in range(100):
            item = group * 100 + row
            blocks.append(f"Archive note {item:05d}. Inventory record batch {group:03d}, recess depth {item % 719}.")
        (load / name).write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
        output.append(f"load/{name}")
    return output


async def _client_flow(config: RagConfig, url: str, fixtures: Path, target: str, run_directory: Path) -> dict:
    """Импортировать корпус, зафиксировать достоверные ответы и измерить двуязычную выдачу."""
    prefix = run_directory.name
    sources = _write_controls(run_directory, fixtures)
    if target == "cpu":
        sources += _write_load(run_directory)
    relevance = _read_fixture(fixtures, "relevance.json")
    if relevance["schema_version"] != 1:
        raise RuntimeErrorCode("acceptance_fixture")
    reports = {}
    searches = []
    counts = Counter()
    seen_kinds = set()
    controls = {}
    async with httpx2.AsyncClient(timeout=960, trust_env=False, follow_redirects=False) as http:
        async with Client(streamable_http_client(url, http_client=http), cache=None) as client:
            names = {item.name for item in (await client.list_tools()).tools}
            if not {"rag_index", "rag_search", "rag_get"} <= names:
                raise RuntimeErrorCode("acceptance_discovery")
            for file in sources:
                result = await client.call_tool("rag_index", {"file": f"{prefix}/{file}"})
                report = _payload(result, "index")
                if report.get("status") not in ("published", "reused", "partial") or not report.get("active_version_id"):
                    raise RuntimeErrorCode("acceptance_publication")
                reports[file] = report
            formula_search = _payload(await client.call_tool("rag_search", {
                "query": "Find an equation with a square root or integral.", "kind": "formula",
                "file": f"{prefix}/formula-layout.pdf", "limit": 10,
            }), "control_formulas")
            formula_metadata = []
            for hit in formula_search["matches"]:
                metadata = _payload(await client.call_tool("rag_get", {"id": hit["id"]}), "control_formula_metadata")
                if hit["location"] != {"page": 1} or metadata["location"] != {"page": 1}:
                    raise RuntimeErrorCode("acceptance_pdf_locator")
                formula_metadata.append(metadata)
            if not {"inline", "display"} <= {item.get("placement") for item in formula_metadata}:
                raise RuntimeErrorCode("acceptance_pdf_formula_types")
            table_search = _payload(await client.call_tool("rag_search", {
                "query": "Find a table with an area value of 42.", "kind": "table", "file": f"{prefix}/hybrid-probe.pdf",
            }), "control_pdf_table")
            if not any(item["location"] == {"page": 2} and "42" in item["excerpt"] for item in table_search["matches"]):
                raise RuntimeErrorCode("acceptance_pdf_table_values")
            controls["formulas"] = formula_metadata
            controls["scanned_table"] = table_search
            for probe in relevance["queries"]:
                started = monotonic()
                result = _payload(await client.call_tool("rag_search", {
                    "query": probe["query"], "limit": relevance["targets"]["top_k"],
                }), "search")
                elapsed = monotonic() - started
                expected = f"{prefix}/{probe['file']}"
                hits = result["matches"]
                hit = any(item["file"] == expected and item["kind"] == probe["kind"] for item in hits)
                if hit:
                    counts[probe["language"]] += 1
                    seen_kinds.add(probe["kind"])
                searches.append({**probe, "hit": hit, "seconds": elapsed,
                                 "scores": [result_item["score"] for result_item in hits], "matches": hits})

            question = "Какое числовое значение получил опыт с площадью прямоугольника?"
            start = monotonic()
            search = _payload(await client.call_tool("rag_search", {"query": question, "kind": "text",
                                                                   "file": f"{prefix}/geometry.txt"}), "host_search")
            search_elapsed = monotonic() - start
            if not search["matches"]:
                raise RuntimeErrorCode("acceptance_host_source")
            identity = search["matches"][0]["id"]
            metadata = _payload(await client.call_tool("rag_get", {"id": identity}), "host_metadata")
            reference = next(item for item in metadata["representations"] if item["role"] == "text")
            start = monotonic()
            content = _payload(await client.call_tool("rag_get", {"id": identity, "view": "content",
                               "representation_id": reference["representation_id"]}), "host_content")
            elapsed = monotonic() - start
            raw = b64decode(content["data_base64"], validate=True)
            if content["next_offset"] is not None or sha256(raw).hexdigest() != content["sha256"]:
                raise RuntimeErrorCode("acceptance_host_digest")
    with open_store(config.state_dir, readonly=True) as db:
        prefix_pattern = prefix + "/%"
        active_files = db.execute("SELECT count(*) FROM sources WHERE file LIKE ? AND active_version_id IS NOT NULL",
                                  (prefix_pattern,)).get
        unique_materials = db.execute(
            """SELECT count(DISTINCT m.material_id)
               FROM sources AS s JOIN materials AS m ON m.version_id = s.active_version_id
               JOIN search_entries AS e USING(material_id) WHERE s.file LIKE ?""", (prefix_pattern,),
        ).get
    targets = relevance["targets"]
    relevance_ok = (
        all(counts[language] >= targets["minimum_matches_per_language"] for language in ("ru", "en"))
        and set(targets["kinds"]) <= seen_kinds
        and all(item["seconds"] <= config.limits.search_timeout_seconds for item in searches)
    )
    return {"reports": reports, "controls": controls, "relevance": searches,
            "hits_by_language": dict(counts), "relevance_ok": relevance_ok,
            "load": {"active_files": active_files, "unique_materials": unique_materials},
            "host": {"question": question, "search": search, "get": content, "excerpt_utf8": raw.decode("utf-8"),
                     "search_seconds": search_elapsed, "get_seconds": elapsed}}


def _verified_tests(bundle: Path) -> Path:
    """Разрешить запуск только тестов из проверенного офлайн-комплекта."""
    directory = bundle / "acceptance-tests"
    records = {}
    for line in (bundle / "SHA256SUMS").read_text().splitlines():
        digest, relative = line.split("  ", 1)
        if relative.startswith("acceptance-tests/"):
            records[relative] = digest
    files = [path for path in directory.rglob("*") if path.is_file()]
    if not records or {path.relative_to(bundle).as_posix() for path in files} != records.keys():
        raise RuntimeErrorCode("acceptance_tests_manifest")
    for path in files:
        if path.is_symlink() or not path.resolve().is_relative_to(directory):
            raise RuntimeErrorCode("acceptance_tests_path")
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != records[path.relative_to(bundle).as_posix()]:
                raise RuntimeErrorCode("acceptance_tests_digest")
    return directory


def _run_cpu_checks(bundle: Path) -> dict:
    """Выполнить группы контрольных тестов с собственными каталогами и loopback-портами."""
    tests = _verified_tests(bundle)
    environment = {
        **os.environ, "PYTHONPATH": str(tests), "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
        "MCP_RAG_PROBE_LLAMA": str(bundle), "MCP_RAG_PROBE_QDRANT": str(bundle / "bin/qdrant"),
        "MCP_RAG_PROBE_MODELS_ROOT": str(bundle / "models"), "MCP_RAG_PROBE_RASTER_WORD": str(bundle),
        "MCP_RAG_PROBE_WORD_FIXTURES": str(tests / "fixtures"), "MCP_RAG_PROBE_PDF": "1",
        "MCP_RAG_PROBE_WRITER": "1", "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "1",
    }
    suites = (
        (("SC-001", "SC-002"), ["test_documents"]),
        (("SC-004", "SC-006"), ["test_publication", "test_tools", "test_snapshot"]),
        (("SC-007",), ["test_code"]),
        (("SC-008",), ["test_inference", "test_ranking"]),
    )
    result = {}
    for checks, modules in suites:
        try:
            completed = subprocess.run(
                [sys.executable, "-m", "unittest", "-v", *modules], env=environment, cwd=tests,
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=900,
            )
            passed = completed.returncode == 0 and "skipped=" not in completed.stderr
        except subprocess.TimeoutExpired:
            passed = False
        result.update(dict.fromkeys(checks, passed))
    return result


def acceptance_report(
    config: RagConfig, mcp_url: str, generator_url: str, fixtures: Path, target: str, report_path: Path,
) -> bool:
    """Выполнить реальные пробы, сохранить трассу и отразить оставшиеся проверки."""
    parsed = urlsplit(mcp_url)
    origin = loopback_origin(f"{parsed.scheme}://{parsed.netloc}", "mcp_url")
    if parsed.path != "/mcp" or parsed.fragment or parsed.query:
        raise RuntimeErrorCode("acceptance_mcp_endpoint")
    generator_url = loopback_origin(generator_url, "generator_url")
    fingerprint = verify_attestation(config)
    runtime, digest = read_private_json(config.inference.runtime_dir / RUNTIME_FILE)
    if digest != fingerprint.runtime_sha256 or runtime["target"] != target:
        raise RuntimeErrorCode("acceptance_runtime_mismatch")
    check_runtime_config(config, runtime, generator_url=generator_url)
    lock = load_artifact_lock(config.inference.artifact_lock)
    directory = config.source_root / f"acceptance-{uuid4().hex}"
    directory.mkdir(mode=0o700)
    output = {"profile": target, "profile_id": fingerprint.profile_id, "runtime_id": fingerprint.runtime_id,
              "python": sys.version.split()[0], "machine": platform.machine(), "processor": platform.processor(),
              "run_directory": directory.name}
    try:
        flow = asyncio.run(_client_flow(config, origin + "/mcp", fixtures, target, directory))
        output.update(flow)
        host = flow["host"]
        prompt = (f"Question: {host['question']}\nUse only this retrieved source from MCP. "
                  f"Reply with the result and its source filename.\n{host['search']['matches'][0]['file']}\n"
                  f"{host['excerpt_utf8']}")
        if verify_attestation(config, role="generator") != fingerprint:
            raise RuntimeErrorCode("runtime_changed")
        generator = InferenceClient(config.inference, profile_from_lock(lock), generator_url=generator_url)
        host["answer"] = generator.generate(prompt, monotonic() + 45, max_tokens=96)
        if verify_attestation(config, role="generator") != fingerprint:
            raise RuntimeErrorCode("runtime_changed")
        host_ok = ("42" in host["answer"] and "geometry.txt" in host["answer"]
                   and host["search_seconds"] <= config.limits.search_timeout_seconds
                   and host["get_seconds"] <= config.limits.get_timeout_seconds)
        size_ok = target != "cpu" or (flow["load"]["active_files"] >= 100 and flow["load"]["unique_materials"] >= 10000)
        output["checks"] = {"SC-003": flow["relevance_ok"], "SC-005": host_ok and size_ok}
        if target == "cpu":
            output["checks"].update(_run_cpu_checks(config.inference.artifact_lock.parent))
        memory = next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                      if line.startswith("MemTotal:"))
        output["memory_kib"] = int(memory)
        output["available_cores"] = len(os.sched_getaffinity(0))
        if not output["processor"]:
            output["processor"] = next((line.partition(":")[2].strip()
                                        for line in Path("/proc/cpuinfo").read_text().splitlines()
                                        if line.startswith("model name")), platform.machine())
        output["versions"] = {
            "llama_cpp": lock["embedding_profile"]["llama_cpp_commit"],
            "reranker": lock["artifacts"]["reranker"]["revision"],
            "qdrant": lock["artifacts"]["qdrant"]["origin"].rsplit("/", 1)[-1],
        }
    except (RuntimeError, OSError, ValueError, KeyError):
        output["failure"] = "acceptance_stage_failed"
    output["passed"] = ("failure" not in output and bool(output.get("checks"))
                        and all(value is True for value in output["checks"].values()))
    write_private_json(report_path, output)
    return output["passed"]
