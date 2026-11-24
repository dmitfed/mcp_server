"""Межпроцессные регрессии точки коммита на реальных SQLite и Qdrant."""

from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

from mcp_rag_tool.admin import exclude_file, init_corpus, prune_index
from mcp_rag_tool.config import ExtractConfig, InferenceConfig, Limits, RagConfig, load_artifact_lock
from mcp_rag_tool.index import index_file, upload_entries
from mcp_rag_tool.inference import profile_from_lock
from mcp_rag_tool.sqlite_store import open_store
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


def _writer(config: RagConfig, signal, allow, withhold_answer: bool = False) -> None:
    """Остановить импорт по барьеру после записи Qdrant или после коммита."""
    def at_barrier(*args, **kwargs) -> None:
        """Подтвердить настоящие точки перед уведомлением родительского теста."""
        upload_entries(*args, **kwargs)
        if not withhold_answer:
            signal.send("points_applied")
            if not allow.wait(15):
                raise TimeoutError("barrier timeout")

    with (patch("mcp_rag_tool.index.AttestedInference", _DeterministicInference),
          patch("mcp_rag_tool.index.upload_entries", at_barrier)):
        response = index_file(config, "source.txt", "normal", True, monotonic() + 30)
        if withhold_answer:
            signal.send("committed")
            if not allow.wait(15):
                raise TimeoutError("barrier timeout")
        signal.send(response)


def _pruner(config: RagConfig, signal) -> None:
    """Вызвать настоящую очистку в процессе с независимым дескриптором flock."""
    signal.send("started")
    signal.send(prune_index(config, monotonic() + 20))


class PublicationTests(QdrantFixture):
    """Сверить результаты при коммите, аварийной остановке и потерянном ответе."""

    def _setup_corpus(self, root: Path) -> RagConfig:
        """Опубликовать пустое поколение через настоящие хранилища."""
        source, state = root / "sources", root / "state"
        source.mkdir(mode=0o700)
        state.mkdir(mode=0o700)
        (source / "source.txt").write_text("Контрольная публикация SQLite и Qdrant.")
        lock = Path(__file__).parent / "fixtures" / "artifacts.lock.json"
        config = RagConfig(source, state, root / "journal", self.store.config,
                           InferenceConfig(self.url, self.url, self.url, lock, state / "runtime"),
                           ExtractConfig(root, root, root, root, ()), Limits())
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
                        self.assertEqual(writer_in.recv()["status"], "published")
                    else:
                        writer.terminate()
                    writer.join(8)
                    self.assertTrue(pruner_in.poll(8))
                    self.assertEqual(pruner_in.recv()["deleted_points"], 0 if commit else 1)
                    pruner.join(8)
                    self.assertEqual(pruner.exitcode, 0)
                with open_store(config.state_dir, readonly=True) as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM index_points").get, int(commit))

    def test_lost_response_retries_committed_version(self) -> None:
        """Потерять ответ после коммита и подтвердить переиспользование версии и отчёт."""
        context = get_context("fork")
        with TemporaryDirectory() as directory:
            config = self._setup_corpus(Path(directory))
            receive, send = context.Pipe(duplex=False)
            allow = context.Event()
            writer = self._process(context, _writer, (config, send, allow, True))
            with receive, send:
                self.assertTrue(receive.poll(10))
                self.assertEqual(receive.recv(), "committed")
                writer.terminate()
                writer.join(8)
            with patch("mcp_rag_tool.index.AttestedInference", _DeterministicInference):
                response = index_file(config, "source.txt", "normal", True, monotonic() + 10)
            self.assertEqual(response["status"], "reused")
            with open_store(config.state_dir, readonly=True) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM versions").get, 1)
                self.assertEqual(db.execute("SELECT count(*) FROM reports").get, 2)

    def test_exclusion_blocks_older_attempt_at_commit(self) -> None:
        """Увеличить эпоху до коммита и сохранить прежнюю попытку в истории."""
        context = get_context("fork")
        with TemporaryDirectory() as directory:
            config = self._setup_corpus(Path(directory))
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
            with open_store(config.state_dir, readonly=True) as db:
                self.assertEqual(db.execute("SELECT excluded, exclusion_epoch FROM sources").get, (1, 1))
            self.assertEqual(prune_index(config, monotonic() + 10)["deleted_points"], 1)
