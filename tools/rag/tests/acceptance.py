"""Проверки закреплённых моделей и релевантности RAG на локальном стенде."""

import argparse
from base64 import b64encode
from contextlib import ExitStack, contextmanager
from hashlib import file_digest, sha256
import json
from math import isfinite
import os
from pathlib import Path
import platform
import socket
import struct
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener
import unittest
from unittest.mock import patch
import zlib


_HTTP = build_opener(ProxyHandler({}))


def _artifact(bundle: Path, record: dict) -> Path:
    """Проверить байты конкретного артефакта до передачи его движку."""
    path = (bundle / record["path"]).resolve(strict=True)
    if not path.is_relative_to(bundle):
        raise ValueError("Артефакт находится вне комплекта")
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != record["sha256"]:
        raise ValueError(f"Контрольная сумма артефакта не совпала: {record['path']}")
    return path


def _request(endpoint: str, path: str, payload: dict | None = None) -> dict:
    """Вызвать прямой loopback HTTP с ограниченными временем и размером."""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(endpoint + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with _HTTP.open(request, timeout=45 if payload is not None else 2) as response:
            body = response.read(1024 * 1024 + 1)
    except HTTPError as error:
        # При прогреве /health возвращает 503. Закрываем его ответ перед повтором.
        error.close()
        raise
    if len(body) > 1024 * 1024:
        raise ValueError("Ответ модели превысил бюджет пробы")
    return json.loads(body)


@contextmanager
def _server(binary: Path, model: Path, flags: list[str], threads: int):
    """Поднять один проверяемый экземпляр llama-server без сети и GPU.

    Роли проверяются по очереди, чтобы расход памяти ранних проб не зависел
    от числа весов в комплекте. При сбое выдаётся только стартовый хвост
    лога на синтетических данных. Каждый процесс завершается при выходе.
    """
    with socket.socket() as socket_candidate:
        socket_candidate.bind(("127.0.0.1", 0))
        port = socket_candidate.getsockname()[1]
    # Начальные параметры сервера не наследуют внешние переменные LLAMA_ARG_*.
    environment = {"LANG": "C.UTF-8", "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"}
    endpoint = f"http://127.0.0.1:{port}"
    command = [
        str(binary), "--model", str(model), "--host", "127.0.0.1", "--port", str(port),
        "--threads", str(threads), "--parallel", "1", "--device", "none", "--offline", "--no-webui",
        *flags,
    ]
    with TemporaryFile() as startup_log:
        process = subprocess.Popen(command, stdout=startup_log, stderr=subprocess.STDOUT, env=environment)
        try:
            deadline = monotonic() + 120
            while monotonic() < deadline and process.poll() is None:
                try:
                    ready = _request(endpoint, "/health").get("status") == "ok"
                except (URLError, TimeoutError):
                    ready = False
                if ready:
                    yield endpoint
                    return
                sleep(0.15)
            startup_log.seek(max(0, startup_log.seek(0, os.SEEK_END) - 4096))
            tail = startup_log.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"llama-server не стартовал ({model.name}):\n{tail}")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def _profile_id(profile: dict) -> str:
    """Получить полный SHA-256 канонического JSON профиля по контракту."""
    content = json.dumps(
        profile, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"),
    )
    return sha256(content.encode("utf-8")).hexdigest()


def _embedding_probes(
    binary: Path, model: Path, profile: dict, probes: list[dict], threads: int,
) -> list[dict]:
    """Снять независимые эталонные векторы из закреплённого запуска.

    Контрольный текст запроса проходит формат инструкции. Документ
    получает собственный префикс. Проверяются алиас, длина, конечность
    компонент и нормализация, затем сохраняется исходная точность ответа.
    """
    alias = f"rag-embed-{_profile_id(profile)}"
    with _server(binary, model, [
        "--embedding", "--pooling", profile["pooling"], "--alias", alias,
        "--ctx-size", str(profile["context_size"]), "--embd-normalize", str(profile["normalization"]),
    ], threads) as endpoint:
        results = []
        for probe in probes:
            text = probe["text"]
            if probe["kind"] == "query":
                text = f"Instruct: {profile['query_instruction']}\nQuery:{text}"
            else:
                text = profile["document_prefix"] + text
            result = _request(endpoint, "/v1/embeddings", {"input": text, "encoding_format": "float"})
            if result["model"] != alias:
                raise ValueError("HTTP-алиас эмбеддера не совпал с профилем")
            (item,) = result["data"]
            vector = item["embedding"]
            if item["index"] != 0 or len(vector) != profile["dimension"] or not all(map(isfinite, vector)):
                raise ValueError("Проба эмбеддера вернула некорректный вектор")
            if abs(sum(component**2 for component in vector) - 1) > 1e-4:
                raise ValueError("Проба эмбеддера вернула вектор без ожидаемой нормализации")
            results.append({**probe, "vector": vector})
        return results


def _reranker_probe(binary: Path, model: Path, probe: dict, threads: int) -> list[dict]:
    """Потребовать полные конечные оценки и продвижение размеченной пары."""
    with _server(binary, model, ["--reranking", "--ctx-size", "4096"], threads) as endpoint:
        response = _request(endpoint, "/reranking", {
            "query": probe["query"], "documents": probe["documents"], "top_n": len(probe["documents"]),
        })
    results = response["results"]
    if sorted(row["index"] for row in results) != list(range(len(probe["documents"]))):
        raise ValueError("Реранкер пропустил позицию или оценил её дважды")
    if not all(isfinite(row["relevance_score"]) and 0 <= row["relevance_score"] <= 1 for row in results):
        raise ValueError("Реранкер вернул некорректную оценку")
    if results[0]["index"] != probe["expected_first"] or results[0]["relevance_score"] <= results[1]["relevance_score"]:
        raise ValueError("Реранкер не продвинул релевантный документ контрольной пары")
    return results


def _red_image() -> str:
    """Собрать локальное PNG-поле для независимой проверки визуального входа."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        """Сериализовать блок PNG с длиной и контрольной суммой CRC."""
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    side = 96
    header = struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)
    scanline = b"\x00" + b"\xf5\x00\x00" * side
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(scanline * side)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + b64encode(png).decode("ascii")


def _chat_probe(
    binary: Path, model: Path, flags: list[str], content: str | list[dict], expected: str, threads: int,
) -> str:
    """Проверить текстовый или визуальный ответ с ограниченной генерацией."""
    with _server(binary, model, [
        "--ctx-size", "4096", "--jinja", "--reasoning", "off", *flags,
    ], threads) as endpoint:
        response = _request(endpoint, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": content}],
            "temperature": 0, "max_tokens": 24,
        })
    answer = response["choices"][0]["message"]["content"]
    if not isinstance(answer, str) or expected.casefold() not in answer.casefold():
        raise ValueError(f"Ответ контрольного чата не подтвердил ожидаемый результат: {expected}")
    return answer


async def _assert_unavailable_reranker(client, file: str) -> None:
    """Различить пустой векторный пул и отказ реранжирования на активном файле."""
    arguments = {"query": "Найди контрольный текст", "file": file, "limit": 1}
    empty = await client.call_tool("rag_search", {**arguments, "kind": "formula"})
    if empty.is_error or empty.structured_content != {"matches": []}:
        raise AssertionError(("empty_pool", empty.content))
    populated = await client.call_tool("rag_search", {**arguments, "kind": "text"})
    if not populated.is_error or populated.content[0].text != "Tool handler failed":
        raise AssertionError(("nonempty_pool", populated.content))


@unittest.skipUnless(os.environ.get("MCP_RAG_PROBE_LLAMA") and os.environ.get("MCP_RAG_PROBE_QDRANT"),
                     "требуются закреплённые локальные модели и Qdrant")
class RerankingAcceptanceTests(unittest.TestCase):
    """Проверить критерии SC-003 и SC-008 без подготовки нагрузочного корпуса T042."""

    def test_relevance_and_real_promotion(self) -> None:
        """Найти двуязычные эталоны и измерить продвижение на рабочем маршруте MCP."""
        import asyncio

        import httpx2
        from mcp import Client
        from mcp.client.streamable_http import streamable_http_client

        from mcp_rag_tool.acceptance import (
            _index_reference, _measure_promotion, _measure_relevance, _read_fixture, _write_relevance_sources,
        )
        from mcp_rag_tool.admin import init_corpus
        from mcp_rag_tool.check import preflight
        from mcp_rag_tool.model_runtime import ROLES, launch, stop
        from test_qdrant_store import QdrantFixture
        from test_tools import _server as serve_mcp, _write_search_config, _write_search_host

        fixtures = Path(__file__).resolve().parent / "fixtures"
        bundle = Path(os.environ["MCP_RAG_PROBE_LLAMA"]).resolve()
        models = Path(os.environ.get("MCP_RAG_PROBE_MODELS_ROOT", bundle / "models")).resolve()
        qdrant = QdrantFixture()
        self.addCleanup(qdrant.doCleanups)
        qdrant.setUp()
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with ExitStack() as ports:
                sockets = [ports.enter_context(socket.socket()) for _ in ROLES]
                for endpoint in sockets:
                    endpoint.bind(("127.0.0.1", 0))
                origins = [f"http://127.0.0.1:{endpoint.getsockname()[1]}" for endpoint in sockets]
            rag, config = _write_search_config(root, qdrant.store.config, models, origins)
            directory = config.source_root / "relevance"
            directory.mkdir(mode=0o700)
            _write_relevance_sources(directory, fixtures)
            relevance = _read_fixture(fixtures, "relevance.json")

            async def scenario(url: str) -> tuple[dict, dict]:
                """Импортировать источники эталонов и вызвать обе проверки с одним хостом."""
                async with httpx2.AsyncClient(timeout=60, trust_env=False) as http:
                    async with Client(streamable_http_client(url, http_client=http), cache=None) as client:
                        for file in dict.fromkeys(probe["file"] for probe in relevance["queries"]):
                            await _index_reference(client, f"{directory.name}/{file}")
                        bilingual = await _measure_relevance(client, config, directory.name, relevance)
                        return bilingual, await _measure_promotion(client, config, directory, relevance["promotion"])

            runtime = config.inference.runtime_dir
            try:
                launch(config, bundle, "cpu", origins[3])
                # Этот прогон использует тексты и Markdown. Writer
                # проверяется отдельно в группе приёмки документов.
                with patch("mcp_rag_tool.check.probe_office"):
                    preflight(config, "cpu", origins[3])
                init_corpus(config, monotonic() + 25)
                manifest = fixtures.parents[1] / "rag-module.json"
                with serve_mcp(_write_search_host(root, manifest), rag) as url:
                    bilingual, promotion = asyncio.run(scenario(url))
            finally:
                if runtime.is_dir():
                    stop(runtime)

        missed = [(row["language"], row["file"], row["trace_valid"])
                  for row in bilingual["relevance"] if not row["hit"]]
        score_rows = [(row["vector_position"], row["vector_score"], row["rerank_score"])
                      for row in promotion["trace"]["candidates"]]
        print(f"SC-003 {bilingual['hits_by_language']} {bilingual['relevance_kinds']}", flush=True)
        print(f"SC-008 {promotion['vector_position']} → {promotion['final_position']} "
              f"при K={promotion['limit']}, пул {len(score_rows)}", flush=True)
        self.assertTrue(bilingual["relevance_ok"], (bilingual["hits_by_language"], missed))
        self.assertTrue(promotion["passed"], (promotion["vector_position"], promotion["final_position"],
                                             promotion["trace_valid"], promotion["mcp_agrees_with_trace"], score_rows))


@unittest.skipUnless(os.environ.get("MCP_RAG_PROBE_LLAMA") and os.environ.get("MCP_RAG_PROBE_QDRANT"),
                     "требуются закреплённые локальные модели и Qdrant")
class LoadAcceptanceTests(unittest.TestCase):
    """Проверить SC-005 на свежем корпусе с настоящим хостом и моделями CPU."""

    def test_cpu_load_and_generator(self) -> None:
        """Загрузить исходники через MCP и проверить отчёт о поиске и генерации."""
        from mcp_rag_tool.acceptance import acceptance_report
        from mcp_rag_tool.admin import init_corpus
        from mcp_rag_tool.check import preflight
        from mcp_rag_tool.model_runtime import ROLES, launch, stop
        from test_qdrant_store import QdrantFixture
        from test_tools import _server as serve_mcp, _write_search_config, _write_search_host

        fixtures = Path(__file__).resolve().parent / "fixtures"
        bundle = Path(os.environ["MCP_RAG_PROBE_LLAMA"]).resolve()
        models = Path(os.environ.get("MCP_RAG_PROBE_MODELS_ROOT", bundle / "models")).resolve()
        qdrant = QdrantFixture()
        self.addCleanup(qdrant.doCleanups)
        qdrant.setUp()
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            report_path = Path(os.environ.get("MCP_RAG_PROBE_LOAD_REPORT", root / "acceptance.json"))
            with ExitStack() as ports:
                sockets = [ports.enter_context(socket.socket()) for _ in ROLES]
                for endpoint in sockets:
                    endpoint.bind(("127.0.0.1", 0))
                origins = [f"http://127.0.0.1:{endpoint.getsockname()[1]}" for endpoint in sockets]
            rag, config = _write_search_config(root, qdrant.store.config, models, origins)
            runtime = config.inference.runtime_dir
            try:
                launch(config, bundle, "cpu", origins[3], threads=8)
                # Для SC-005 входы состоят из текста, Markdown, рисунка и кода.
                # Изолированный Writer проверяется отдельно в приёмке документов.
                with patch("mcp_rag_tool.check.probe_office"):
                    preflight(config, "cpu", origins[3])
                init_corpus(config, monotonic() + 25)
                manifest = fixtures.parents[1] / "rag-module.json"
                with serve_mcp(_write_search_host(root, manifest), rag) as url:
                    passed = acceptance_report(config, url, origins[3], fixtures, "cpu", report_path, load_only=True)
                report = json.loads(report_path.read_text(encoding="utf-8"))
            finally:
                if runtime.is_dir():
                    stop(runtime)

        print(f"SC-005 {report.get('checks', report.get('failure'))}", flush=True)
        self.assertTrue(passed, report.get("checks", report.get("failure_code")))
        load, host = report["load"], report["host"]
        self.assertGreaterEqual(load["active_files"], 100)
        self.assertGreaterEqual(load["unique_materials"], 10000)
        self.assertGreaterEqual(load["confirmed_points"], load["unique_materials"])
        self.assertEqual(len(report["relevance"]), 12)
        self.assertEqual(host["get_arguments"]["id"], host["search"]["matches"][0]["id"])
        self.assertIn(host["excerpt_utf8"], host["generator_prompt"])
        print(f"SC-005 {load['active_files']} файлов, {load['unique_materials']} материалов, "
              f"поиск {host['search_seconds']:.2f} с, чтение {host['get_seconds']:.3f} с", flush=True)


def main() -> None:
    """Выполнить выбранные пробы и записать измеренный результат в отдельный JSON.

    Отчёт содержит только данные заданных эталонов. Измерение никогда не
    меняет доверенную ведомость автоматически. Новые векторы можно
    зафиксировать после проверки происхождения отчёта и состояния стенда.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--role", nargs="+", choices=("embedding", "reranker", "describe", "generator"),
                        default=("embedding", "reranker", "describe", "generator"))
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Число потоков должно быть положительным")

    system = platform.freedesktop_os_release()
    if (system.get("ID"), system.get("VERSION_ID"), platform.machine()) != ("debian", "13", "x86_64"):
        parser.error("Эталонные пробы требуют Debian 13 amd64")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    bundle = args.bundle.resolve(strict=True)
    artifacts = manifest["artifacts"]
    engine = artifacts["llama_cpu"]
    binary = _artifact(bundle, engine)
    for name, digest in engine["libraries"].items():
        _artifact(bundle, {"path": str(Path(engine["path"]).parent / name), "sha256": digest})
    build = subprocess.check_output([str(binary), "--version"], stderr=subprocess.STDOUT, text=True)
    if "build 12359, commit b1b770d90" not in build:
        raise ValueError("Версия движка не соответствует зафиксированному b12359")

    report = {"platform": system, "build": build.splitlines()[0], "threads": args.threads}
    if "embedding" in args.role:
        profile = manifest["embedding_profile"]
        model = _artifact(bundle, artifacts["embedding"])
        probes = manifest["checks"]["embedding"]
        tolerance = manifest["checks"]["embedding_abs_tolerance"]
        # Эталоны связаны с профилем ведомости. Вторая серия независимо
        # подтверждает, что смену pooling можно обнаружить на тех же текстах.
        vectors = {
            pooling: _embedding_probes(binary, model, {**profile, "pooling": pooling}, probes, args.threads)
            for pooling in ("last", "mean")
        }
        for left, right in zip(vectors["last"], vectors["mean"], strict=True):
            if max(abs(a - b) for a, b in zip(left["vector"], right["vector"], strict=True)) <= tolerance:
                raise ValueError("Контрольный текст не различает last и mean")
        for probe, observed in zip(probes, vectors[profile["pooling"]], strict=True):
            reference = probe.get("vector")
            if reference is not None and max(
                abs(a - b) for a, b in zip(reference, observed["vector"], strict=True)
            ) > tolerance:
                raise ValueError("Контрольный вектор вышел за допуск выбранной ведомости")
        report["embedding"] = vectors
    if "reranker" in args.role:
        report["reranker"] = _reranker_probe(
            binary, _artifact(bundle, artifacts["reranker"]), manifest["checks"]["reranker"], args.threads,
        )
    if "describe" in args.role:
        projector = _artifact(bundle, artifacts["projector"])
        report["describe"] = _chat_probe(
            binary, _artifact(bundle, artifacts["describe"]), ["--mmproj", str(projector), "--no-mmproj-offload"],
            [{"type": "text", "text": "Name the main color in the image, in one English word."},
             {"type": "image_url", "image_url": {"url": _red_image()}}],
            "red", args.threads,
        )
    if "generator" in args.role:
        report["generator"] = _chat_probe(
            binary, _artifact(bundle, artifacts["generator"]), [],
            "Answer with just the number: what is 40 plus 2?", "42", args.threads,
        )
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
