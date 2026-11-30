"""Межпроцессные регрессии точки коммита на реальных SQLite и Qdrant."""

from base64 import b64decode
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from multiprocessing import get_context
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from time import monotonic
from unittest import skipUnless
from unittest.mock import patch

from mcp_rag_tool.admin import exclude_file, init_corpus, prune_index, rebuild_corpus
from mcp_rag_tool.check import preflight
from mcp_rag_tool.config import ExtractConfig, InferenceConfig, Limits, RagConfig, load_artifact_lock
from mcp_rag_tool.index import SnapshotError, _ready_index, index_file, maintenance_lock, upload_entries
from mcp_rag_tool.inference import InferenceError, profile_from_lock
from mcp_rag_tool.model_runtime import ROLES, launch, stop
from mcp_rag_tool.qdrant_store import QdrantError, QdrantStore
from mcp_rag_tool.retrieval import get_material, search_materials
from mcp_rag_tool.sqlite_store import catalog_state, open_store, write_transaction
from test_qdrant_store import QdrantFixture


class _DeterministicInference:
    """Стабильные тестовые векторы для изоляции протокола публикации."""

    def __init__(self, config: RagConfig):
        """Использовать реальный идентификатор профиля из контрольной ведомости."""
        self.profile = profile_from_lock(load_artifact_lock(config.inference.artifact_lock))

    def verify_current(self) -> None:
        """Подтвердить неизменность этой тестовой модели на всём вызове."""

    def embed(self, texts, *, query: bool, deadline: float) -> list[list[float]]:
        """Сформировать один нормированный вектор нужной размерности на запись."""
        return [[1.0] + [0.0] * 1023 for _ in texts]

    def describe(self, prompt: str, deadline: float, *, image: bytes | None = None, max_tokens: int) -> str:
        """Вернуть стабильное описание контрольного изображения для проверки импорта."""
        return "Изображение с контрольной формулой." if image is not None else "CLEAR"

    def rerank(self, query: str, texts: list[str], deadline: float) -> list[float]:
        """Пропустить все найденные точки, чтобы проверять именно видимость версий."""
        return [1.0] * len(texts)


def _require_maintenance_lock(config: RagConfig) -> None:
    """Проверить, что независимый дескриптор не может начать очистку."""
    try:
        with maintenance_lock(config.state_dir, exclusive=True, deadline=monotonic() + 0.08):
            raise AssertionError("publication must hold maintenance lock")
    except SnapshotError as error:
        if str(error) != "snapshot_timeout":
            raise


def _writer(config: RagConfig, signal, allow) -> None:
    """Остановить импорт по барьеру после подтверждения записи Qdrant."""
    def read_target(db):
        """Сверить блокировку уже при первом обращении к целевому поколению."""
        _require_maintenance_lock(config)
        return _ready_index(db)

    def at_barrier(*args, **kwargs) -> None:
        """Подтвердить настоящие точки перед уведомлением родительского теста."""
        upload_entries(*args, **kwargs)
        signal.send("points_applied")
        if not allow.wait(15):
            raise TimeoutError("barrier timeout")

    with (patch("mcp_rag_tool.index.AttestedInference", _DeterministicInference),
          patch("mcp_rag_tool.index._ready_index", read_target),
          patch("mcp_rag_tool.index.upload_entries", at_barrier)):
        signal.send(index_file(config, "source.txt", "normal", True, monotonic() + 30))


def _pruner(config: RagConfig, signal) -> None:
    """Вызвать настоящую очистку в процессе с независимым дескриптором flock."""
    signal.send("started")
    signal.send(prune_index(config, monotonic() + 20))


def _initializer(config: RagConfig, signal, allow) -> None:
    """Удержать первый init сразу после подтверждения пустой коллекции Qdrant."""
    ensure_collection = QdrantStore.ensure_collection

    def after_confirmation(store: QdrantStore, collection: str, deadline: float) -> None:
        """Передать родительскому процессу имя физической коллекции для независимой сверки."""
        _require_maintenance_lock(config)
        ensure_collection(store, collection, deadline)
        signal.send(collection)
        if not allow.wait(15):
            raise TimeoutError("barrier timeout")

    with (patch("mcp_rag_tool.admin.AttestedInference", _DeterministicInference),
          patch.object(QdrantStore, "ensure_collection", after_confirmation)):
        signal.send(init_corpus(config, monotonic() + 30))


def _publisher_at_commit(config: RagConfig, operation: str, signal, allow_commit, allow_exit) -> None:
    """Обрамить настоящий коммит, пока вызывающая операция всё ещё держит flock."""
    if operation == "index":
        target = "mcp_rag_tool.index"
        pointer = "SELECT active_version_id FROM sources WHERE file = 'source.txt'"
    else:
        target = "mcp_rag_tool.admin"
        pointer = "SELECT ready_generation_id FROM corpus"

    def read_catalog(db):
        """Проверить, что rebuild держит блокировку при чтении исходного каталога."""
        _require_maintenance_lock(config)
        return catalog_state(db)

    @contextmanager
    def transaction_with_barriers(db):
        """Остановить только транзакцию смены указателя, пропуская служебные записи."""
        with write_transaction(db):
            old = db.execute(pointer).get
            yield
            new = db.execute(pointer).get
            changed = new is not None and old != new
            if changed:
                signal.send(("before_commit", new))
                if not allow_commit.wait(15):
                    raise TimeoutError("commit barrier timeout")
        if changed:
            signal.send(("after_commit", new))
            if not allow_exit.wait(15):
                raise TimeoutError("exit barrier timeout")

    deadline = monotonic() + 30
    catalog = patch("mcp_rag_tool.admin.catalog_state", read_catalog) if operation == "rebuild" else nullcontext()
    with (catalog, patch(target + ".AttestedInference", _DeterministicInference),
          patch(target + ".write_transaction", transaction_with_barriers)):
        if operation == "index":
            result = index_file(config, "source.txt", "normal", True, deadline)
        else:
            result = {"init": init_corpus, "rebuild": rebuild_corpus}[operation](config, deadline)
        signal.send(result)


def _publisher_at_vector_write(config: RagConfig, operation: str, stage: str, signal, allow) -> None:
    """Дать родительскому процессу заменить модели после записи настоящих векторов."""
    method = "upsert" if stage == "first_batch" else "verify_expected"
    original = getattr(QdrantStore, method)
    signaled = False

    def pause_after_write(store: QdrantStore, collection: str, points, deadline: float) -> None:
        """Подтвердить запись первого пакета или последнее чтение всех ожидаемых точек."""
        nonlocal signaled
        original(store, collection, points, deadline)
        if not signaled:
            signaled = True
            signal.send((method, len(points)))
            if not allow.wait(150):
                raise TimeoutError("runtime replacement barrier timeout")

    with patch.object(QdrantStore, method, pause_after_write):
        deadline = monotonic() + 180
        try:
            if operation == "index":
                index_file(config, "many.md", "normal", True, deadline)
            else:
                rebuild_corpus(config, deadline)
        except InferenceError as error:
            signal.send(str(error))
        else:
            signal.send("published")


class PublicationTests(QdrantFixture):
    """Сверить результаты при коммите, аварийной остановке и потерянном ответе."""

    def _setup_corpus(self, root: Path, *, initialize: bool = True) -> RagConfig:
        """Подготовить стенд и при необходимости опубликовать пустое поколение."""
        source, state = root / "sources", root / "state"
        source.mkdir(mode=0o700)
        state.mkdir(mode=0o700)
        (source / "source.txt").write_text("Контрольная публикация SQLite и Qdrant.")
        lock = Path(__file__).parent / "fixtures" / "artifacts.lock.json"
        config = RagConfig(source, state, root / "journal", self.store.config,
                           InferenceConfig(self.url, self.url, self.url, lock, state / "runtime"),
                           ExtractConfig(root, root, root, root, ()), Limits())
        if initialize:
            with patch("mcp_rag_tool.admin.AttestedInference", _DeterministicInference):
                init_corpus(config, monotonic() + 10)
        return config

    def _process(self, context, target, args):
        """Запустить тестовый процесс и зарегистрировать его безопасное завершение."""
        process = context.Process(target=target, args=args)
        process.start()
        self.addCleanup(self._ensure_stopped, process)
        return process

    @staticmethod
    def _ensure_stopped(process) -> None:
        """Снять тестовый барьер при аварии и дождаться дочернего процесса."""
        if process.is_alive():
            process.terminate()
        process.join(5)
        if process.is_alive():
            process.kill()
            process.join()

    def test_prune_waits_until_commit_or_interrupted_write(self) -> None:
        """Очистка ждёт публикацию и удаляет только неподтверждённую активным указателем точку."""
        context = get_context("fork")
        for commit in (True, False):
            with self.subTest(commit=commit), TemporaryDirectory() as directory:
                config = self._setup_corpus(Path(directory))
                with patch("mcp_rag_tool.index.AttestedInference", _DeterministicInference):
                    first = index_file(config, "source.txt", "normal", True, monotonic() + 10)
                (config.source_root / "source.txt").write_text("Новая версия для проверки атомарной публикации.")
                active = first["version_id"]
                writer_in, writer_out = context.Pipe(duplex=False)
                pruner_in, pruner_out = context.Pipe(duplex=False)
                allow = context.Event()
                writer = self._process(context, _writer, (config, writer_out, allow))
                with writer_in, writer_out, pruner_in, pruner_out:
                    self.assertTrue(writer_in.poll(10))
                    self.assertEqual(writer_in.recv(), "points_applied")
                    pruner = self._process(context, _pruner, (config, pruner_out))
                    self.assertTrue(pruner_in.poll(5))
                    self.assertEqual(pruner_in.recv(), "started")
                    self.assertFalse(pruner_in.poll(0.25))
                    if commit:
                        allow.set()
                        self.assertTrue(writer_in.poll(8))
                        response = writer_in.recv()
                        self.assertEqual(response["status"], "published")
                        active = response["version_id"]
                    else:
                        writer.terminate()
                    writer.join(8)
                    self.assertTrue(pruner_in.poll(8))
                    self.assertEqual(pruner_in.recv()["deleted_points"], 1)
                    pruner.join(8)
                    self.assertEqual(pruner.exitcode, 0)
                with open_store(config.state_dir, readonly=True) as db:
                    self.assertEqual(db.execute("SELECT version_id FROM index_points").get, active)
                with patch("mcp_rag_tool.inference.AttestedInference", _DeterministicInference):
                    results = search_materials(config, "Атомарная публикация", 1, monotonic() + 10, threshold=0)
                self.assertEqual([match["version_id"] for match in results["matches"]], [active])

    def test_interrupted_first_init_can_be_pruned_and_retried(self) -> None:
        """Убрать коллекцию после SIGKILL между её созданием и публикацией указателя."""
        context = get_context("fork")
        with TemporaryDirectory() as directory:
            config = self._setup_corpus(Path(directory), initialize=False)
            incoming, outgoing = context.Pipe(duplex=False)
            allow = context.Event()
            writer = self._process(context, _initializer, (config, outgoing, allow))
            with incoming, outgoing:
                self.assertTrue(incoming.poll(10))
                collection = incoming.recv()
                self.store.check_collection(collection, monotonic() + 5)
                writer.kill()
                writer.join(8)
                self.assertFalse(writer.is_alive())
            with open_store(config.state_dir, readonly=True) as db:
                self.assertIsNone(db.execute("SELECT ready_generation_id FROM corpus").get)
                self.assertEqual(db.execute("SELECT state FROM generations WHERE collection = ?", (collection,)).get,
                                 "building")
            self.assertEqual(prune_index(config, monotonic() + 10), {"deleted_points": 0, "deleted_generations": 1})
            with self.assertRaises(QdrantError):
                self.store.check_collection(collection, monotonic() + 5)
            with patch("mcp_rag_tool.admin.AttestedInference", _DeterministicInference):
                first = init_corpus(config, monotonic() + 10)
                self.assertEqual(prune_index(config, monotonic() + 10), {"deleted_points": 0, "deleted_generations": 0})
                self.assertEqual(init_corpus(config, monotonic() + 10), first)
            with patch("mcp_rag_tool.index.AttestedInference", _DeterministicInference):
                self.assertEqual(index_file(config, "source.txt", "normal", True, monotonic() + 10)["status"],
                                 "published")

    def test_prune_waits_on_both_sides_of_commit(self) -> None:
        """Подтвердить видимость указателей и ожидание очистки до выхода издателя."""
        context = get_context("fork")
        for operation in ("init", "index", "rebuild"):
            with self.subTest(operation=operation), TemporaryDirectory() as directory:
                config = self._setup_corpus(Path(directory), initialize=operation != "init")
                version = None
                if operation == "rebuild":
                    with patch("mcp_rag_tool.index.AttestedInference", _DeterministicInference):
                        result = index_file(config, "source.txt", "normal", True, monotonic() + 10)
                    version = result["version_id"]
                    (config.source_root / "source.txt").unlink()
                    with open_store(config.state_dir, readonly=True) as db:
                        old_pointer = db.execute("SELECT ready_generation_id FROM corpus").get
                else:
                    old_pointer = None

                pointer = ("SELECT active_version_id FROM sources" if operation == "index"
                           else "SELECT ready_generation_id FROM corpus")
                publish_in, publish_out = context.Pipe(duplex=False)
                prune_in, prune_out = context.Pipe(duplex=False)
                allow_commit, allow_exit = context.Event(), context.Event()
                with publish_in, publish_out, prune_in, prune_out:
                    publisher = self._process(context, _publisher_at_commit,
                                              (config, operation, publish_out, allow_commit, allow_exit))
                    self.assertTrue(publish_in.poll(10))
                    stage, new_pointer = publish_in.recv()
                    self.assertEqual(stage, "before_commit")
                    with open_store(config.state_dir, readonly=True) as db:
                        self.assertEqual(db.execute(pointer).get, old_pointer)
                    pruner = self._process(context, _pruner, (config, prune_out))
                    self.assertTrue(prune_in.poll(5))
                    self.assertEqual(prune_in.recv(), "started")
                    self.assertFalse(prune_in.poll(0.25))

                    allow_commit.set()
                    self.assertTrue(publish_in.poll(8))
                    self.assertEqual(publish_in.recv(), ("after_commit", new_pointer))
                    with open_store(config.state_dir, readonly=True) as db:
                        self.assertEqual(db.execute(pointer).get, new_pointer)
                    self.assertFalse(prune_in.poll(0.25))

                    allow_exit.set()
                    self.assertTrue(publish_in.poll(8))
                    result = publish_in.recv()
                    pointer_key = "version_id" if operation == "index" else "generation_id"
                    self.assertEqual(result[pointer_key], new_pointer)
                    self.assertTrue(prune_in.poll(8))
                    self.assertEqual(prune_in.recv(), {"deleted_points": 0, "deleted_generations": int(operation == "rebuild")})
                    publisher.join(8)
                    pruner.join(8)
                    self.assertEqual(publisher.exitcode, 0)
                    self.assertEqual(pruner.exitcode, 0)

                with patch("mcp_rag_tool.inference.AttestedInference", _DeterministicInference):
                    result = search_materials(config, "Контрольная публикация", 1, monotonic() + 10, threshold=0)
                expected = {"init": [], "index": [new_pointer], "rebuild": [version]}
                self.assertEqual([match["version_id"] for match in result["matches"]], expected[operation])

    def test_interrupted_rebuild_prunes_only_unpublished_generation(self) -> None:
        """Прервать переключение поколения и сохранить результаты поиска из старой коллекции."""
        context = get_context("fork")
        with TemporaryDirectory() as directory:
            config = self._setup_corpus(Path(directory))
            with patch("mcp_rag_tool.index.AttestedInference", _DeterministicInference):
                first = index_file(config, "source.txt", "normal", True, monotonic() + 10)
            with open_store(config.state_dir, readonly=True) as db:
                ready = db.execute("SELECT ready_generation_id FROM corpus").get

            incoming, outgoing = context.Pipe(duplex=False)
            allow_commit, allow_exit = context.Event(), context.Event()
            with incoming, outgoing:
                publisher = self._process(context, _publisher_at_commit,
                                          (config, "rebuild", outgoing, allow_commit, allow_exit))
                self.assertTrue(incoming.poll(10))
                stage, pending = incoming.recv()
                self.assertEqual(stage, "before_commit")
                publisher.kill()
                publisher.join(8)
                self.assertFalse(publisher.is_alive())
            with open_store(config.state_dir, readonly=True) as db:
                pending_collection = db.execute("SELECT collection FROM generations WHERE generation_id = ?",
                                                (pending,)).get
                self.assertEqual(db.execute("SELECT ready_generation_id FROM corpus").get, ready)
            self.store.check_collection(pending_collection, monotonic() + 5)
            self.assertEqual(prune_index(config, monotonic() + 10), {"deleted_points": 0, "deleted_generations": 1})
            with self.assertRaises(QdrantError):
                self.store.check_collection(pending_collection, monotonic() + 5)
            with patch("mcp_rag_tool.inference.AttestedInference", _DeterministicInference):
                results = search_materials(config, "Контрольная публикация", 1, monotonic() + 10, threshold=0)
            self.assertEqual([match["version_id"] for match in results["matches"]], [first["version_id"]])

    def test_qdrant_write_failure_keeps_previous_version(self) -> None:
        """Получить отказ Qdrant на записи нового снимка и сохранить старую выдачу при повторе."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = self._setup_corpus(root)
            rejected_key = root / "wrong-qdrant-key"
            rejected_key.touch(mode=0o600)
            rejected_key.write_text("incorrect-local-qdrant-key\n")
            rejected = replace(config, qdrant=replace(config.qdrant, api_key_file=rejected_key))
            with patch("mcp_rag_tool.index.AttestedInference", _DeterministicInference):
                first = index_file(config, "source.txt", "normal", True, monotonic() + 10)
                (config.source_root / "source.txt").write_text("Новый текст после ошибки записи.")
                with self.assertRaises(QdrantError):
                    index_file(rejected, "source.txt", "normal", True, monotonic() + 10)
                with (patch.object(QdrantStore, "verify_expected", side_effect=QdrantError("qdrant_expected_points")),
                      self.assertRaisesRegex(QdrantError, "qdrant_expected_points")):
                    index_file(config, "source.txt", "normal", True, monotonic() + 10)
            with patch("mcp_rag_tool.inference.AttestedInference", _DeterministicInference):
                results = search_materials(config, "Контрольная публикация", 1, monotonic() + 10, threshold=0)
            self.assertEqual([match["version_id"] for match in results["matches"]], [first["version_id"]])
            self.assertEqual(prune_index(config, monotonic() + 10)["deleted_points"], 2)
            with patch("mcp_rag_tool.index.AttestedInference", _DeterministicInference):
                retry = index_file(config, "source.txt", "normal", True, monotonic() + 10)
            self.assertEqual(retry["status"], "published")
            self.assertNotEqual(retry["version_id"], first["version_id"])

    def test_markdown_asset_changes_snapshot_and_partial_retry(self) -> None:
        """Переобработать тот же Markdown после появления и исчезновения ресурса."""
        with TemporaryDirectory() as directory:
            config = self._setup_corpus(Path(directory))
            source = config.source_root / "figure.md"
            source.write_text("# Отчёт\n\nКонтрольный текст.\n\n![Формула](plate.png)\n")
            asset = config.source_root / "plate.png"
            image = (Path(__file__).parent / "fixtures" / "formula-layout-probe.png").read_bytes()
            with patch("mcp_rag_tool.index.AttestedInference", _DeterministicInference):
                first = index_file(config, source.name, "normal", True, monotonic() + 10)
                self.assertEqual((first["status"], first["published"]), ("partial", True))
                second = index_file(config, source.name, "normal", True, monotonic() + 10)
                self.assertEqual((second["status"], second["published"]), ("partial", False))
                self.assertEqual(second["active_version_id"], first["version_id"])
                asset.write_bytes(image)
                complete = index_file(config, source.name, "normal", True, monotonic() + 10)
                self.assertEqual((complete["status"], complete["published"]), ("published", True))
                duplicate = index_file(config, source.name, "normal", True, monotonic() + 10)
                self.assertEqual((duplicate["status"], duplicate["version_id"]), ("reused", complete["version_id"]))
                asset.unlink()
                missing = index_file(config, source.name, "normal", True, monotonic() + 10)
                self.assertEqual((missing["status"], missing["published"]), ("partial", False))
                self.assertEqual(missing["active_version_id"], complete["version_id"])
            with open_store(config.state_dir, readonly=True) as db:
                rows = db.execute(
                    """SELECT snapshot_sha256, snapshot_resources.state, source_blob_id FROM versions
                       JOIN snapshot_resources USING(version_id) ORDER BY capture_seq""",
                ).fetchall()
                self.assertEqual([state for _, state, _ in rows], ["missing", "missing", "present", "missing"])
                self.assertEqual(len({blob for _, _, blob in rows}), 1)
                self.assertEqual(rows[0][0], rows[-1][0])
                self.assertNotEqual(rows[0][0], rows[2][0])
                material, representation = db.execute(
                    """SELECT material_id, representation_id FROM materials JOIN representations USING(material_id)
                       WHERE version_id = ? AND kind = 'image' AND role = 'original'""", (complete["version_id"],),
                ).get
                part = get_material(db, material, view="content", representation_id=representation, length=len(image))
                self.assertEqual(b64decode(part["data_base64"]), image)

    @skipUnless(os.environ.get("MCP_RAG_PROBE_LLAMA"), "требуется закреплённый CPU-комплект llama.cpp")
    def test_same_profile_runtime_replacement_rejects_prepared_vectors(self) -> None:
        """При новом preflight того же профиля отклонить старые векторы и выполнить новый расчёт."""
        # Наблюдатель моделей запускает поток ожидания. Spawn оставляет
        # этот поток в родителе и поднимает издателя с чистым процессом.
        context = get_context("spawn")
        bundle = Path(os.environ["MCP_RAG_PROBE_LLAMA"])
        models = bundle / "models"
        with TemporaryDirectory() as directory:
            config = self._setup_corpus(Path(directory), initialize=False)
            sockets = []
            try:
                for _ in ROLES:
                    bound = socket.socket()
                    sockets.append(bound)
                    bound.bind(("127.0.0.1", 0))
                endpoints = [f"http://127.0.0.1:{bound.getsockname()[1]}" for bound in sockets]
            finally:
                for bound in sockets:
                    bound.close()
            runtime = config.inference.runtime_dir
            config = replace(
                config, inference=InferenceConfig(*endpoints[:3], config.inference.artifact_lock, runtime),
                extract=ExtractConfig(models / "docling", models / "PP-DocLayoutV2", models / "PP-FormulaNet_plus-S",
                                      models / "tessdata", ()),
            )

            def launch_and_attest() -> dict:
                """Запустить независимые экземпляры ролей и выполнить подходящую стенду проверку Writer."""
                launch(config, bundle, "cpu", endpoints[3])
                writer = (nullcontext() if os.environ.get("MCP_RAG_PROBE_WRITER") == "1"
                          else patch("mcp_rag_tool.check.probe_office"))
                with writer:
                    return preflight(config, "cpu", endpoints[3])

            try:
                proof = launch_and_attest()
                init_corpus(config, monotonic() + 25)
                source = config.source_root / "many.md"

                def write_source(revision: int) -> None:
                    """Создать отдельный блок Markdown для каждой из 18 ожидаемых точек."""
                    paragraphs = [f"Reference experiment {revision}, observation {number}." for number in range(18)]
                    source.write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")

                write_source(0)
                self.assertEqual(index_file(config, source.name, "normal", True, monotonic() + 60)["status"],
                                 "published")
                for operation in ("index", "rebuild"):
                    for stage in ("first_batch", "confirmed"):
                        with self.subTest(operation=operation, stage=stage):
                            if operation == "index":
                                write_source(1 if stage == "first_batch" else 2)
                                pointer = "SELECT active_version_id FROM sources"
                            else:
                                pointer = "SELECT ready_generation_id FROM corpus"
                            with open_store(config.state_dir, readonly=True) as db:
                                previous = db.execute(pointer).get
                            incoming, outgoing = context.Pipe(duplex=False)
                            allow = context.Event()
                            with incoming, outgoing:
                                publisher = self._process(context, _publisher_at_vector_write,
                                                          (config, operation, stage, outgoing, allow))
                                self.assertTrue(incoming.poll(45))
                                expected = ("upsert", 16) if stage == "first_batch" else ("verify_expected", 18)
                                self.assertEqual(incoming.recv(), expected)
                                stop(runtime)
                                replaced = launch_and_attest()
                                self.assertEqual(replaced["profile_id"], proof["profile_id"])
                                self.assertNotEqual(replaced["runtime_id"], proof["runtime_id"])
                                proof = replaced
                                allow.set()
                                self.assertTrue(incoming.poll(15))
                                self.assertEqual(incoming.recv(), "runtime_changed")
                                publisher.join(8)
                                self.assertEqual(publisher.exitcode, 0)

                            with open_store(config.state_dir, readonly=True) as db:
                                self.assertEqual(db.execute(pointer).get, previous)
                            pruned = prune_index(config, monotonic() + 15)
                            if operation == "index":
                                self.assertEqual(pruned["deleted_points"], 18)
                                retry = index_file(config, source.name, "normal", True, monotonic() + 60)
                                self.assertEqual(retry["status"], "published")
                                pointer_key = "version_id"
                            else:
                                self.assertGreaterEqual(pruned["deleted_generations"], 1)
                                retry = rebuild_corpus(config, monotonic() + 60)
                                pointer_key = "generation_id"
                            self.assertNotEqual(retry[pointer_key], previous)
                            with open_store(config.state_dir, readonly=True) as db:
                                self.assertEqual(db.execute(pointer).get, retry[pointer_key])
                                self.assertEqual(db.execute(
                                    """SELECT count(*) FROM index_points AS p JOIN corpus AS c
                                       ON p.generation_id = c.ready_generation_id
                                       JOIN sources AS s ON p.version_id = s.active_version_id""",
                                ).get, 18)
                            # Старые точки после успешного обновления остаются
                            # в физическом индексе до следующей очистки.
                            prune_index(config, monotonic() + 15)
            finally:
                if runtime.is_dir():
                    stop(runtime)

    def test_lost_response_retries_committed_version(self) -> None:
        """Потерять ответ после коммита и подтвердить переиспользование версии и отчёт."""
        context = get_context("fork")
        with TemporaryDirectory() as directory:
            config = self._setup_corpus(Path(directory))
            receive, send = context.Pipe(duplex=False)
            allow_commit, allow_exit = context.Event(), context.Event()
            writer = self._process(context, _publisher_at_commit, (config, "index", send, allow_commit, allow_exit))
            with receive, send:
                self.assertTrue(receive.poll(10))
                stage, version = receive.recv()
                self.assertEqual(stage, "before_commit")
                allow_commit.set()
                self.assertTrue(receive.poll(8))
                self.assertEqual(receive.recv(), ("after_commit", version))
                self.assertFalse(receive.poll(0.25), "ответ должен остаться на барьере после коммита")
                writer.kill()
                writer.join(8)
                self.assertFalse(writer.is_alive())
            with patch("mcp_rag_tool.inference.AttestedInference", _DeterministicInference):
                results = search_materials(config, "Контрольная публикация", 1, monotonic() + 10, threshold=0)
            self.assertEqual([match["version_id"] for match in results["matches"]], [version])
            with patch("mcp_rag_tool.index.AttestedInference", _DeterministicInference):
                response = index_file(config, "source.txt", "normal", True, monotonic() + 10)
            self.assertEqual(response["status"], "reused")
            self.assertEqual(response["version_id"], version)
            with open_store(config.state_dir, readonly=True) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM versions").get, 1)
                self.assertEqual(db.execute("SELECT count(*) FROM reports").get, 2)

    def test_later_snapshot_publishes_first(self) -> None:
        """Поздний снимок выигрывает, а одинаковые снимки возвращают общие идентификаторы."""
        context = get_context("fork")
        for change_source in (False, True):
            with self.subTest(change_source=change_source), TemporaryDirectory() as directory:
                config = self._setup_corpus(Path(directory))
                incoming, outgoing = context.Pipe(duplex=False)
                allow = context.Event()
                earlier = self._process(context, _writer, (config, outgoing, allow))
                with incoming, outgoing:
                    self.assertTrue(incoming.poll(10))
                    self.assertEqual(incoming.recv(), "points_applied")
                    if change_source:
                        (config.source_root / "source.txt").write_text("Новый снимок опередил старый.")
                    with patch("mcp_rag_tool.index.AttestedInference", _DeterministicInference):
                        later = index_file(config, "source.txt", "normal", True, monotonic() + 10)
                    self.assertEqual(later["status"], "published")
                    allow.set()
                    self.assertTrue(incoming.poll(8))
                    result = incoming.recv()
                earlier.join(8)
                self.assertEqual(earlier.exitcode, 0)
                self.assertEqual(result["active_version_id"], later["version_id"])
                if change_source:
                    self.assertEqual(result["status"], "superseded")
                    self.assertNotEqual(result["version_id"], later["version_id"])
                else:
                    self.assertEqual(result["status"], "reused")
                    self.assertEqual(result["version_id"], later["version_id"])
                    self.assertEqual(result["counts"], later["counts"])
                self.assertEqual(prune_index(config, monotonic() + 10)["deleted_points"], 1)
                with open_store(config.state_dir, readonly=True) as db:
                    self.assertEqual(db.execute("SELECT active_version_id FROM sources").get, later["version_id"])
                    self.assertEqual(db.execute("SELECT count(*) FROM index_points").get, 1)

    def test_exclusion_blocks_older_attempt_at_commit(self) -> None:
        """Оставить источник исключённым до явной публикации и сохранить прежние материалы."""
        context = get_context("fork")
        with TemporaryDirectory() as directory:
            config = self._setup_corpus(Path(directory))
            with patch("mcp_rag_tool.index.AttestedInference", _DeterministicInference):
                previous = index_file(config, "source.txt", "normal", True, monotonic() + 10)["version_id"]
            (config.source_root / "source.txt").write_text("Текст для явного возврата в поиск.")
            incoming, outgoing = context.Pipe(duplex=False)
            allow = context.Event()
            writer = self._process(context, _writer, (config, outgoing, allow))
            with incoming, outgoing:
                self.assertTrue(incoming.poll(10))
                self.assertEqual(incoming.recv(), "points_applied")
                self.assertTrue(exclude_file(config, "source.txt", monotonic() + 5)["excluded"])
                allow.set()
                self.assertTrue(incoming.poll(8))
                response = incoming.recv()
                self.assertEqual(response["status"], "superseded")
                self.assertIsNone(response["active_version_id"])
                writer.join(8)
                self.assertEqual(writer.exitcode, 0)
            with open_store(config.state_dir, readonly=True) as db:
                self.assertEqual(db.execute("SELECT excluded, exclusion_epoch FROM sources").get, (1, 1))
                old_material = db.execute("SELECT material_id FROM materials WHERE version_id = ?", (previous,)).get
            self.assertEqual(prune_index(config, monotonic() + 10)["deleted_points"], 2)
            with patch("mcp_rag_tool.inference.AttestedInference", _DeterministicInference):
                self.assertEqual(search_materials(config, "Текст", 1, monotonic() + 10, threshold=0),
                                 {"matches": []})
            with patch("mcp_rag_tool.index.AttestedInference", _DeterministicInference):
                self.assertEqual(index_file(config, "source.txt", "normal", True, monotonic() + 10)["status"],
                                 "excluded")
                republished = index_file(config, "source.txt", "publish", True, monotonic() + 10)
            self.assertEqual(republished["status"], "published")
            with open_store(config.state_dir, readonly=True) as db:
                self.assertEqual(get_material(db, old_material)["version_id"], previous)
            with patch("mcp_rag_tool.inference.AttestedInference", _DeterministicInference):
                results = search_materials(config, "Текст", 1, monotonic() + 10, threshold=0)
            self.assertEqual([match["version_id"] for match in results["matches"]], [republished["version_id"]])
