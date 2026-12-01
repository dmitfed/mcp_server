"""Сквозная локальная приёмка RAG через MCP SDK и генерацию llama.cpp."""

import asyncio
from base64 import b64decode
from collections import Counter
from hashlib import file_digest, sha256
import json
from math import isclose, isfinite
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from time import monotonic
from urllib.parse import urlsplit
from uuid import uuid4
from zipfile import ZipFile

import apsw
import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from .config import RagConfig, load_artifact_lock, loopback_origin
from .index import _expected_payloads, maintenance_lock
from .inference import InferenceClient, profile_from_lock
from .model_runtime import RUNTIME_FILE, RuntimeErrorCode, check_runtime_config, read_private_json, verify_attestation, write_private_json
from .qdrant_store import QdrantStore
from .retrieval import search_materials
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


async def _read_control_structure(client: Client, metadata: dict) -> dict:
    """Считать и проверить компактное JSON-представление из ответа rag_get."""
    representation = next((item for item in metadata["representations"] if item["role"] == "structured"), None)
    if representation is None:
        raise RuntimeErrorCode("acceptance_pdf_structure")
    content = _payload(await client.call_tool("rag_get", {
        "id": metadata["id"], "view": "content", "representation_id": representation["representation_id"],
    }), "control_structure")
    raw = b64decode(content["data_base64"], validate=True)
    if (content["next_offset"] is not None or len(raw) != representation["size"]
            or sha256(raw).hexdigest() != representation["sha256"]):
        raise RuntimeErrorCode("acceptance_pdf_structure")
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise RuntimeErrorCode("acceptance_pdf_structure")
    return result


def _formula_key(notation: str) -> str:
    """Сравнить контрольный LaTeX без пробелов и необязательных скобок индекса."""
    return re.sub(r"(?<!\\)([_^])\{([A-Za-z0-9])\}", r"\1\2", "".join(notation.split()))


def _write_relevance_sources(directory: Path, fixtures: Path) -> list[str]:
    """Подготовить исходники и документы для двуязычных запросов по пяти типам."""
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
    return list(sources)


def _write_controls(directory: Path, fixtures: Path) -> list[str]:
    """Дополнить эталоны релевантности входами для проверок Word и PDF."""
    from PIL import Image

    sources = _write_relevance_sources(directory, fixtures)
    docx = _read_fixture(fixtures, "documents.json")["native_docx_parser"]["xml"]
    with ZipFile(directory / "equation.docx", "w") as archive:
        archive.writestr("word/document.xml", docx.encode("utf-8"))
    for filename in ("raster-equation.doc", "hybrid-probe.pdf"):
        shutil.copy2(fixtures / filename, directory / filename)
    with Image.open(fixtures / "formula-layout-probe.png") as layout:
        layout.convert("RGB").save(directory / "formula-layout.pdf", format="PDF", resolution=144, quality=100)
    return [*sources, "equation.docx", "raster-equation.doc", "hybrid-probe.pdf", "formula-layout.pdf"]


def _write_load(directory: Path, manifest: dict) -> list[str]:
    """Создать сырые файлы по версии и seed, затем сверить контрольные файлы.

    Глубина каждой записи получается из SHA-256 пары seed и номера
    наблюдения, поэтому те же исходники воспроизводятся на любом стенде.
    Пустая строка между записями создаёт отдельные материалы Markdown.
    """
    files, blocks_per_file, seed = (manifest[key] for key in ("files", "blocks_per_file", "seed"))
    checks = manifest["sha256"]
    if (manifest["schema_version"] != 1 or manifest["generator_version"] != 1
            or manifest["relevance_fixture"] != "relevance.json"
            or type(seed) is not int or type(files) is not int or type(blocks_per_file) is not int
            or files < 100 or files * blocks_per_file < 10000 or not isinstance(checks, dict) or not checks):
        raise RuntimeErrorCode("acceptance_load_manifest")
    load = directory / "load"
    load.mkdir()
    output = []
    for group in range(files):
        file = f"load/sample-{group:03d}.md"
        blocks = []
        for row in range(blocks_per_file):
            item = group * blocks_per_file + row
            sample = sha256(f"{seed}:{item}".encode("ascii")).digest()
            depth = int.from_bytes(sample[:4], "big") % 719
            blocks.append(f"Archive note {item:05d}. Inventory record batch {group:03d}, recess depth {depth}.")
        content = ("\n\n".join(blocks) + "\n").encode("ascii")
        if file in checks and sha256(content).hexdigest() != checks[file]:
            raise RuntimeErrorCode("acceptance_load_digest")
        (directory / file).write_bytes(content)
        output.append(file)
    if not checks.keys() <= set(output):
        raise RuntimeErrorCode("acceptance_load_manifest")
    return output


def _confirmed_load(config: RagConfig, prefix: str, *, publications: dict[str, dict] | None = None) -> dict:
    """Сверить активный срез приёмки с фактически применёнными точками Qdrant."""
    deadline = monotonic() + config.limits.index_timeout_seconds
    qdrant = QdrantStore(config.qdrant)
    with (maintenance_lock(config.state_dir, exclusive=False, deadline=deadline),
          open_store(config.state_dir, readonly=True) as db, db):
        ready = db.execute(
            """SELECT generation_id, collection FROM generations AS g JOIN corpus AS c
               ON c.ready_generation_id = g.generation_id WHERE g.state = 'ready'""",
        ).fetchone()
        if ready is None:
            raise RuntimeErrorCode("acceptance_load_generation")
        generation, collection = ready
        qdrant.check_collection(collection, deadline)
        files = db.execute(
            """SELECT file, active_version_id FROM sources WHERE substr(file, 1, ?) = ? AND excluded = 0
               AND active_version_id IS NOT NULL ORDER BY file""", (len(prefix) + 1, prefix + "/"),
        ).fetchall()
        # Ответы MCP и хранилища должны указывать на те же опубликованные
        # версии, включая исходники двуязычных запросов.
        if publications is not None and dict(files) != {
            f"{prefix}/{name}": report["active_version_id"] for name, report in publications.items()
        }:
            raise RuntimeErrorCode("acceptance_load_publication")
        materials = set()
        points = 0
        for _, version in files:
            expected = _expected_payloads(db, generation, version)
            entries = db.execute("SELECT count(*) FROM search_entries WHERE version_id = ?", (version,)).get
            if not expected or len(expected) != entries:
                raise RuntimeErrorCode("acceptance_load_points")
            qdrant.verify_expected(collection, expected, deadline)
            points += entries
            materials.update(payload["material_id"] for payload in expected.values())
    return {"active_files": len(files), "unique_materials": len(materials), "confirmed_points": points,
            "generation_id": generation}


def _trace_search(config: RagConfig, arguments: dict) -> dict:
    """Повторить запрос локально для измерения стадий и сверки порядка пула."""
    trace: dict = {}
    result = search_materials(
        config, arguments["query"], arguments["limit"], monotonic() + config.limits.search_timeout_seconds,
        kind=arguments.get("kind"), file=arguments.get("file"),
        threshold=arguments.get("min_score", config.limits.default_min_score), trace=trace,
    )
    candidates = [
        {**item, "vector_position": position} for position, item in enumerate(trace.get("candidates", []), start=1)
    ]
    trace["candidates"] = candidates
    vector_order = dict.fromkeys(item["id"] for item in candidates)
    vector_rank = {identity: rank for rank, identity in enumerate(vector_order, start=1)}
    trace["pool_size"] = len(candidates)
    trace["final"] = [
        {"id": item["id"], "score": item["score"], "vector_rank": vector_rank[item["id"]]}
        for item in result["matches"]
    ]
    return trace


def _trace_is_consistent(trace: dict, *, limit: int, threshold: float) -> bool:
    """Сверить позиции, оценки и итоговый порядок по записанному исходному пулу."""
    candidates = trace["candidates"]
    count = len(candidates)
    if (trace["pool_size"] != count or len({row["point_id"] for row in candidates}) != count
            or [row["vector_position"] for row in candidates] != list(range(1, count + 1))
            or any(not isfinite(row["vector_score"]) or not 0 <= row["rerank_score"] <= 1 for row in candidates)):
        return False
    vector_scores = [row["vector_score"] for row in candidates]
    if any(before < after for before, after in zip(vector_scores, vector_scores[1:])):
        return False
    vector_order = dict.fromkeys(row["id"] for row in candidates)
    vector_rank = {identity: rank for rank, identity in enumerate(vector_order, start=1)}
    highest = {}
    for row in sorted(candidates, key=lambda candidate: -candidate["rerank_score"]):
        if row["rerank_score"] >= threshold:
            highest.setdefault(row["id"], row["rerank_score"])
    expected = [{"id": identity, "score": score, "vector_rank": vector_rank[identity]}
                for identity, score in list(highest.items())[:limit]]
    return trace["final"] == expected


def _matches_reference(row: dict, prefix: str, probe: dict) -> bool:
    """Сопоставить найденный материал с источником, точным местом и разметкой символа."""
    return (row["file"] == f"{prefix}/{probe['file']}" and row["kind"] == probe["kind"]
            and row["location"] == probe["location"]
            and all(row.get(key) == value for key, value in probe.get("match", {}).items()))


async def _index_reference(client: Client, file: str) -> dict:
    """Подтвердить существование активной версии после штатного вызова импорта."""
    report = _payload(await client.call_tool("rag_index", {"file": file}), "index")
    if report.get("status") not in ("published", "reused", "partial") or not report.get("active_version_id"):
        raise RuntimeErrorCode("acceptance_publication")
    return report


async def _measure_relevance(client: Client, config: RagConfig, prefix: str, relevance: dict) -> dict:
    """Проверить двуязычную выдачу и оценку каждого кандидата записанного повторного запроса."""
    targets = relevance["targets"]
    expected_queries = dict.fromkeys(("ru", "en"), targets["queries_per_language"])
    if relevance["schema_version"] != 1 or Counter(probe["language"] for probe in relevance["queries"]) != expected_queries:
        raise RuntimeErrorCode("acceptance_fixture")
    searches = []
    hits_by_language = Counter(dict.fromkeys(expected_queries, 0))
    kinds = set()
    cutoff = targets["top_k"]
    budget = min(45.0, config.limits.search_timeout_seconds)
    threshold = config.limits.default_min_score
    for probe in relevance["queries"]:
        arguments = {"query": probe["query"], "limit": cutoff}
        started = monotonic()
        hits = _payload(await client.call_tool("rag_search", arguments), "search")["matches"]
        elapsed = monotonic() - started
        trace = await asyncio.to_thread(_trace_search, config, arguments)
        trace_ok = _trace_is_consistent(trace, limit=cutoff, threshold=threshold)
        target_ids = {row["id"] for row in hits if _matches_reference(row, prefix, probe)}
        hit = trace_ok and bool(target_ids.intersection(row["id"] for row in trace["final"]))
        if hit:
            hits_by_language[probe["language"]] += 1
            kinds.add(probe["kind"])
        searches.append({**probe, "limit": cutoff, "threshold": threshold, "hit": hit, "seconds": elapsed,
                         "scores": [row["score"] for row in hits], "matches": hits,
                         "trace_valid": trace_ok, "local_trace": trace})
    passed = (
        all(hits_by_language[language] >= targets["minimum_matches_per_language"] for language in expected_queries)
        and set(targets["kinds"]) <= kinds
        and all(row["trace_valid"] and row["seconds"] <= budget for row in searches)
    )
    return {"relevance": searches, "hits_by_language": dict(hits_by_language),
            "relevance_kinds": sorted(kinds), "relevance_ok": passed}


def _write_promotion_source(directory: Path, probe: dict) -> str:
    """Записать размеченный исходник для измерения перестановки реранкером."""
    name = probe["file"]
    (directory / name).write_text("\n\n".join(probe["paragraphs"]) + "\n", encoding="utf-8")
    return name


async def _measure_promotion(
    client: Client, config: RagConfig, directory: Path, probe: dict, *, publication: dict | None = None,
) -> dict:
    """Измерить продвижение размеченного материала настоящим реранкером на отдельном файле.

    Поиск ограничен контрольным файлом. В отчёте сохраняются векторные
    позиции и оценки каждой точки, а также независимый результат MCP.
    """
    if publication is None:
        name = _write_promotion_source(directory, probe)
        publication = await _index_reference(client, f"{directory.name}/{name}")
    file = f"{directory.name}/{probe['file']}"
    args = {"query": probe["query"], "file": file, "kind": probe["kind"], "limit": probe["limit"], "min_score": 0}
    matches = _payload(await client.call_tool("rag_search", args), "promotion")["matches"]
    trace = await asyncio.to_thread(_trace_search, config, args)
    candidates, ranked = trace["candidates"], trace["final"]
    targets = [row for row in candidates if _matches_reference(row, directory.name, probe)]
    target = targets[0] if len(targets) == 1 else None
    initial = target["vector_position"] if target else None
    final = next((position for position, row in enumerate(ranked, start=1) if target and row["id"] == target["id"]), None)
    cutoff = probe["limit"]
    same_result = len(matches) == len(ranked) and all(
        returned["id"] == measured["id"] and isclose(returned["score"], measured["score"], abs_tol=1e-7)
        for returned, measured in zip(matches, ranked, strict=True)
    )
    trace_valid = _trace_is_consistent(trace, limit=cutoff, threshold=0)
    passed = (
        trace_valid and len({row["id"] for row in candidates}) == len(candidates) == len(probe["paragraphs"])
        and all(row["version_id"] == publication["active_version_id"] for row in candidates)
        and initial is not None and initial > cutoff and final is not None and final <= cutoff and same_result
    )
    return {**args, "target_id": target["id"] if target else None, "target_location": probe["location"],
            "vector_position": initial, "final_position": final, "trace_valid": trace_valid,
            "mcp_agrees_with_trace": same_result, "passed": passed,
            "mcp_matches": matches, "trace": trace}


async def _check_documents(client: Client, prefix: str, documents: dict) -> dict:
    """Сверить формулы и материалы скана по ID, нотации, структуре и номеру страницы."""
    formula_search = _payload(await client.call_tool("rag_search", {
        "query": "Find an equation with a square root or integral.", "kind": "formula",
        "file": f"{prefix}/formula-layout.pdf", "limit": 10,
    }), "control_formulas")
    formula_metadata = []
    for hit in formula_search["matches"]:
        metadata = _payload(await client.call_tool("rag_get", {"id": hit["id"]}), "control_formula_metadata")
        if hit["location"] != {"page": 1} or metadata["location"] != {"page": 1}:
            raise RuntimeErrorCode("acceptance_pdf_locator")
        placement = metadata.get("placement")
        if placement in ("inline", "display"):
            structure = await _read_control_structure(client, metadata)
            notation = structure.get("latex")
            expected = documents["formula_layout"][placement + "_latex"]
            if not isinstance(notation, str) or _formula_key(notation) != _formula_key(expected):
                raise RuntimeErrorCode("acceptance_pdf_formula_notation")
        formula_metadata.append(metadata)
    if (not {"inline", "display"} <= {item.get("placement") for item in formula_metadata}
            or len({item["id"] for item in formula_metadata}) != len(formula_metadata)):
        raise RuntimeErrorCode("acceptance_pdf_formula_types")
    hybrid = documents["hybrid_pdf"]
    scan_location = {"page": hybrid["scan_page"]}
    table_search = _payload(await client.call_tool("rag_search", {
        "query": "Find a table with an area value of 42.", "kind": "table", "file": f"{prefix}/hybrid-probe.pdf",
    }), "control_pdf_table")
    table = next((item for item in table_search["matches"]
                  if item["location"] == scan_location and "42" in item["excerpt"]), None)
    if table is None:
        raise RuntimeErrorCode("acceptance_pdf_table_values")
    table_metadata = _payload(await client.call_tool("rag_get", {"id": table["id"]}), "control_table_metadata")
    table_structure = await _read_control_structure(client, table_metadata)
    cells = [[cell["row_start"] - 1, cell["column_start"] - 1, cell["column_end"], cell["text"]]
             for cell in table_structure["cells"]]
    if table_metadata["location"] != scan_location or cells != hybrid["scan_cells"]:
        raise RuntimeErrorCode("acceptance_pdf_table_structure")
    scan = _payload(await client.call_tool("rag_search", {
        "query": hybrid["scan_phrase"], "kind": "text", "file": f"{prefix}/hybrid-probe.pdf",
    }), "control_pdf_scan")
    scan_hit = next((item for item in scan["matches"]
                     if item["location"] == scan_location and hybrid["scan_phrase"] in item["excerpt"]), None)
    if scan_hit is None:
        raise RuntimeErrorCode("acceptance_pdf_scan_text")
    scan_metadata = _payload(await client.call_tool("rag_get", {"id": scan_hit["id"]}), "control_scan_metadata")
    if scan_metadata["location"] != scan_location:
        raise RuntimeErrorCode("acceptance_pdf_locator")
    return {"formulas": formula_metadata, "scanned_table": {"search": table_search, "structure": table_structure},
            "scanned_text": scan_hit}


async def _client_flow(
    config: RagConfig, url: str, fixtures: Path, target: str, run_directory: Path, *, load_only: bool,
) -> dict:
    """Импортировать корпус, зафиксировать достоверные ответы и измерить двуязычную выдачу."""
    prefix = run_directory.name
    write_sources = _write_relevance_sources if load_only else _write_controls
    sources = write_sources(run_directory, fixtures)
    load_manifest = None
    if target == "cpu":
        load_manifest = _read_fixture(fixtures, "load-corpus.json")
        sources += _write_load(run_directory, load_manifest)
    relevance = _read_fixture(fixtures, "relevance.json")
    if relevance["schema_version"] != 1:
        raise RuntimeErrorCode("acceptance_fixture")
    promotion_name = _write_promotion_source(run_directory, relevance["promotion"])
    sources.append(promotion_name)
    reports = {}
    controls = {}
    async with httpx2.AsyncClient(timeout=960, trust_env=False, follow_redirects=False) as http:
        async with Client(streamable_http_client(url, http_client=http), cache=None) as client:
            names = {item.name for item in (await client.list_tools()).tools}
            if not {"rag_index", "rag_search", "rag_get"} <= names:
                raise RuntimeErrorCode("acceptance_discovery")
            for file in sources:
                reports[file] = await _index_reference(client, f"{prefix}/{file}")
            # Проверяем зафиксированный корпус до прогрева и замеров.
            load = await asyncio.to_thread(_confirmed_load, config, prefix, publications=reports)
            if load_manifest is not None:
                load["manifest"] = load_manifest
            if not load_only:
                controls = await _check_documents(client, prefix, _read_fixture(fixtures, "documents.json"))
            bilingual = await _measure_relevance(client, config, prefix, relevance)
            promotion = await _measure_promotion(
                client, config, run_directory, relevance["promotion"], publication=reports[promotion_name],
            )

            question = "Какое числовое значение получил опыт с площадью прямоугольника?"
            arguments = {"query": question, "kind": "text", "file": f"{prefix}/geometry.txt", "limit": 5}
            start = monotonic()
            search = _payload(await client.call_tool("rag_search", arguments), "host_search")
            search_elapsed = monotonic() - start
            host_trace = await asyncio.to_thread(_trace_search, config, arguments)
            if not search["matches"]:
                raise RuntimeErrorCode("acceptance_host_source")
            identity = search["matches"][0]["id"]
            metadata = _payload(await client.call_tool("rag_get", {"id": identity}), "host_metadata")
            reference = next(item for item in metadata["representations"] if item["role"] == "text")
            get_arguments = {"id": identity, "view": "content", "representation_id": reference["representation_id"]}
            start = monotonic()
            content = _payload(await client.call_tool("rag_get", get_arguments), "host_content")
            elapsed = monotonic() - start
            raw = b64decode(content["data_base64"], validate=True)
            if content["next_offset"] is not None or sha256(raw).hexdigest() != content["sha256"]:
                raise RuntimeErrorCode("acceptance_host_digest")
    return {"reports": reports, "controls": controls, **bilingual, "promotion": promotion, "load": load,
            "host": {"question": question, "search_arguments": arguments, "get_arguments": get_arguments,
                     "search": search, "metadata": metadata, "get": content, "excerpt_utf8": raw.decode("utf-8"),
                     "search_seconds": search_elapsed, "get_seconds": elapsed, "local_trace": host_trace}}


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
        (("SC-004", "SC-006", "SC-008"), ["test_publication", "test_tools", "test_snapshot"]),
        (("SC-007",), ["test_code"]),
        (("SC-008",), ["test_inference", "test_ranking", "test_acceptance"]),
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
        for check in checks:
            result[check] = result.get(check, True) and passed
    return result


def acceptance_report(
    config: RagConfig, mcp_url: str, generator_url: str, fixtures: Path, target: str, report_path: Path,
    *, load_only: bool = False,
) -> bool:
    """Выполнить приёмку либо отдельно измерить поиск и генерацию для SC-005."""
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
        flow = asyncio.run(_client_flow(config, origin + "/mcp", fixtures, target, directory, load_only=load_only))
        output.update(flow)
        host = flow["host"]
        # Сохранить ровно тот текст, который передаём генератору. Источник
        # берём из результата поиска, а прочитанное содержимое уже сверено по SHA-256.
        source = host["search"]["matches"][0]["file"]
        prompt = (f"Question: {host['question']}\nUse only this retrieved source from MCP. "
                  f"Reply with the result and its source filename.\n{source}\n{host['excerpt_utf8']}")
        host["generator_prompt"] = prompt
        if verify_attestation(config, role="generator") != fingerprint:
            raise RuntimeErrorCode("runtime_changed")
        generator = InferenceClient(config.inference, profile_from_lock(lock), generator_url=generator_url)
        host["answer"] = generator.generate(prompt, monotonic() + 45, max_tokens=96)
        if verify_attestation(config, role="generator") != fingerprint:
            raise RuntimeErrorCode("runtime_changed")
        host_ok = (
            re.search(r"(?<!\d)42(?!\d)", host["answer"]) is not None
            and Path(source).name in host["answer"]
            and "42" not in host["question"] and Path(source).name not in host["question"]
            and host["search_seconds"] <= min(45.0, config.limits.search_timeout_seconds)
            and host["get_seconds"] <= min(3.0, config.limits.get_timeout_seconds)
            and {"vector_seconds", "rerank_seconds"} <= host["local_trace"].keys()
        )
        size_ok = target != "cpu" or (flow["load"]["active_files"] >= 100 and flow["load"]["unique_materials"] >= 10000)
        output["checks"] = {"SC-003": flow["relevance_ok"], "SC-005": host_ok and size_ok,
                            "SC-008": flow["promotion"]["passed"]}
        if target == "cpu" and not load_only:
            for check, passed in _run_cpu_checks(config.inference.artifact_lock.parent).items():
                output["checks"][check] = output["checks"].get(check, True) and passed
        memory = next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                      if line.startswith("MemTotal:"))
        output["memory_kib"] = int(memory)
        output["available_cores"] = len(os.sched_getaffinity(0))
        output["os"] = platform.freedesktop_os_release()["PRETTY_NAME"]
        threads = {}
        for role, entry in runtime["roles"].items():
            argv = entry["argv"]
            threads[role] = int(argv[argv.index("--threads") + 1])
        output["threads"] = threads
        if not output["processor"]:
            output["processor"] = next((line.partition(":")[2].strip()
                                        for line in Path("/proc/cpuinfo").read_text().splitlines()
                                        if line.startswith("model name")), platform.machine())
        output["versions"] = {
            "llama_cpp": lock["embedding_profile"]["llama_cpp_commit"],
            "embedding": lock["artifacts"]["embedding"]["revision"],
            "reranker": lock["artifacts"]["reranker"]["revision"],
            "describe": lock["artifacts"]["describe"]["revision"],
            "generator": lock["artifacts"]["generator"]["revision"],
            "qdrant": lock["artifacts"]["qdrant"]["origin"].rsplit("/", 1)[-1],
        }
    except (ExceptionGroup, RuntimeError, OSError, ValueError, KeyError, apsw.Error) as error:
        # Транспорт MCP закрывает асинхронные задачи группой исключений.
        # Такой отказ также должен оставить итоговый отчёт.
        output["failure"] = "acceptance_stage_failed"
        # Этапы отчёта используют собственные коды. Сообщения и данные
        # от транспорта или модели в отчёт об ошибке не попадают.
        if isinstance(error, ExceptionGroup):
            stages = error.subgroup(RuntimeErrorCode)
            error = stages.exceptions[0] if stages is not None else error
        if isinstance(error, RuntimeErrorCode):
            output["failure_code"] = str(error)
    output["passed"] = ("failure" not in output and bool(output.get("checks"))
                        and all(value is True for value in output["checks"].values()))
    write_private_json(report_path, output)
    return output["passed"]
