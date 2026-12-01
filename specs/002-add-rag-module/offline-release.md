# Развёртывание офлайн-релиза MCP RAG 0.1.0

## Выберите комплект

| Тег GitHub Releases | Профиль | Платформа |
|---|---|---|
| `rag-v0.1.0-cpu` | `cpu` | Debian 13 amd64, процессор с AVX2. Полная офлайн-приёмка пройдена. |
| `rag-v0.1.0-cuda132` | `cuda132` | Debian 13 amd64, NVIDIA GPU с compute capability от 7.5 и драйвером от 595.45.04. Комплект предназначен для приёмки на NVIDIA-стенде. |

CUDA-комплект содержит сборку llama.cpp b12359 под CUDA 13.2.0,
машинный код для `sm_86` и PTX для `compute_75`. Для других совместимых
архитектур драйвер выполняет JIT-компиляцию PTX. В комплект входят библиотеки
выполнения CUDA. Драйвер NVIDIA и подходящие к используемому ядру системные
зависимости подготовьте на целевой машине до отключения сети.
[Заметки NVIDIA по CUDA 13.2.0](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html)

## Скачайте и проверьте архив

На машине с интернетом скачайте все части `.tar.gz.part-*` и одноимённый
файл `.SHA256SUMS` с одной страницы GitHub Releases. Перенесите их в отдельный
каталог на целевой машине. Для каждого профиля используйте свой каталог.

Выполните команды в Bash из каталога скачанных частей. Значение первого
параметра соответствует выбранному релизу.

```bash
set -euo pipefail
export LC_ALL=C
RAG_PROFILE=cpu                     # cpu или cuda132
RAG_ARCHIVE="mcp-rag-0.1.0-debian13-amd64-$RAG_PROFILE.tar.gz"
sha256sum --check "$RAG_ARCHIVE.SHA256SUMS"
cat "$RAG_ARCHIVE".part-* | tar -xz
(cd rag-offline-kit && sha256sum --check SHA256SUMS)
```

Файл `SHA256SUMS` внутри комплекта охватывает модели, бинарники, DEB,
wheelhouse, конфигурации и инструкцию. По окончании загрузки целевой машине
достаточно сети loopback.

## Установите и запустите

Откройте `rag-offline-kit/docs/quickstart.md` из распакованного архива.
В разделах 2–5 приведены команды установки локальных DEB и wheel с
проверкой хешей, запуска Qdrant и последовательности
`launch → preflight → init → mcp-core → acceptance`.

- Для CPU выполните разделы 2–5 с `export RAG_TARGET=cpu`.
- Для CUDA сначала выполните команды ниже от сервисного пользователя.
  Выберите UUID нужного GPU из вывода `nvidia-smi` и положительное число
  слоёв в пределах доступной видеопамяти. Затем выполните разделы 2–5.

```bash
nvidia-smi --query-gpu=uuid,name,driver_version,compute_cap,memory.total --format=csv
read -r -p 'UUID GPU: ' RAG_GPU_UUID
read -r -p 'Число слоёв на GPU для каждой модели: ' RAG_GPU_LAYERS
export RAG_TARGET=cuda132 RAG_GPU_UUID RAG_GPU_LAYERS
```

Профили используют разные каталоги состояния и порты. Точка входа MCP
для CPU находится на `http://127.0.0.1:8766/mcp`, а для CUDA — на
`http://127.0.0.1:8776/mcp`. Добавляйте файлы в каталог `sources`
выбранного профиля и вызывайте `rag_index` с относительным путём.

Успешная CPU-приёмка сохраняет `rag-runtime-cpu/acceptance-cpu.json`.
Для CUDA итог GPU-проверки сохраняется в
`rag-runtime-cuda132/acceptance-cuda132.json`. В нём сверяются UUID,
привязка процессов к локальным портам, выгрузка слоёв всех четырёх ролей
и проектора и качество поиска. Выполните CUDA-приёмку на целевой машине
перед использованием профиля.

[Руководство в репозитории](quickstart.md)
