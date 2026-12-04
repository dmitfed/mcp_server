# Подключение стороннего инструмента к MCP-серверу

Для подключения нужны три вещи. Python-пакет содержит код инструмента.
JSON-манифест описывает, как этот код публикуется через MCP. TOML-конфиг
сервера указывает, какие манифесты загрузить и какие полномочия выдать.
Пакет устанавливается в то же Python-окружение, из которого запускается
`mcp-core`. Код самого сервера менять не требуется.

| Что подготовить | Кто предоставляет | Где используется |
|---|---|---|
| Wheel или исходники Python-пакета, а также зависимости | Автор модуля | Устанавливаются в окружение `mcp-core` |
| JSON-манифест модуля | Автор модуля | Хранится отдельным файлом по пути из TOML |
| TOML-конфиг экземпляра сервера | Оператор сервера | Передаётся при запуске через `mcp-core --config` |

Если сторонний модуль уже поставляется с совместимым манифестом, возьмите
файлы поставщика и начните с установки в разделе 2. Для обычной Python-библиотеки
подготовьте синхронный адаптер, который вызывает её API и выполняет контракт ниже.
Для инструмента из отдельного MCP-сервера также потребуется адаптер. JSON-манифест
этого ядра указывает на импортируемую Python-функцию.

## 1. Подготовьте пакет и манифест

Пример публикует инструмент `example_text_normalize`. Он приводит строку к
Unicode NFC и заменяет последовательности пробельных символов одним пробелом.
Пример использует отдельное полномочие `example.text.normalize`, чтобы показать,
как конфиг сервера связан с проверкой внутри обработчика.

Из корня репозитория подготовьте внешние каталоги. Подставьте путь к своему
окружению с установленным `mcp-core`, если он отличается от примера.

```bash
MCP_REPO="$(pwd -P)"
MCP_VENV="$HOME/mcp-core-venv"
MCP_CONFIG_DIR="$HOME/mcp-config"
MCP_TOOL_SRC="$HOME/example-text-tools"

mkdir -p "$MCP_TOOL_SRC/example_text_tools" "$MCP_CONFIG_DIR/manifests"
```

Создайте следующие файлы. В корне пакета находится `pyproject.toml`, а
`example_text_tools/__init__.py` может быть пустым.

```text
~/example-text-tools/
├── pyproject.toml
└── example_text_tools/
    ├── __init__.py
    └── tools.py

~/mcp-config/
└── manifests/
    └── example-text-tools.json
```

Файл `~/example-text-tools/pyproject.toml` описывает устанавливаемый пакет.

```toml
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "example-text-tools"
version = "0.1.0"
requires-python = ">=3.13"

[tool.setuptools]
packages = ["example_text_tools"]
```

Укажите зависимости адаптера в `[project].dependencies`, если он использует
сторонние библиотеки. В примере достаточно стандартной библиотеки Python.

Файл `~/example-text-tools/example_text_tools/tools.py` реализует обработчик.

```python
import unicodedata


def normalize_text(arguments, context):
    """Проверить полномочие и вернуть нормализованный текст."""
    if "example.text.normalize" not in context.grants:
        raise PermissionError("Требуется example.text.normalize")

    text = " ".join(arguments["text"].split())
    return {"text": unicodedata.normalize("NFC", text)}
```

Обработчик получает два аргумента, `arguments` и `context`. Первый содержит
словарь, проверенный по `input_schema`. Второй содержит `context.grants`,
неизменяемый набор полномочий экземпляра сервера. Для инструмента, которому
полномочия не нужны, второй аргумент можно назвать `_context`. Успешный
результат — словарь со значениями, сериализуемыми в JSON, со строковыми ключами
и конечными числами. Для отказа в полномочиях выбросьте `PermissionError`.
Обработчик запускается как обычная синхронная функция.

Файл `~/mcp-config/manifests/example-text-tools.json` связывает MCP-имя с кодом.

```json
{
  "contract_version": 1,
  "module_id": "example-text-tools",
  "tools": [
    {
      "name": "example_text_normalize",
      "description": "Привести текст к Unicode NFC и заменить группы пробельных символов одним пробелом.",
      "handler": "example_text_tools.tools:normalize_text",
      "input_schema": {
        "type": "object",
        "properties": {
          "text": {"type": "string", "minLength": 1, "maxLength": 2048}
        },
        "required": ["text"],
        "additionalProperties": false
      }
    }
  ]
}
```

| Поле | Что указать |
|---|---|
| `contract_version` | Целое число `1`. Версия формата манифеста |
| `module_id` | Уникальный идентификатор модуля среди подключённых манифестов |
| `tools` | Массив объявлений. Для нескольких инструментов добавьте отдельный объект на каждый |
| `name` | Имя для `tools/call`. Оно уникально на всём сервере, включая отключённые инструменты. Допустимы 1–128 букв ASCII, цифр, точек, дефисов и подчёркиваний |
| `description` | Непустое описание назначения инструмента для клиента или модели |
| `handler` | Импортируемый путь слева и имя функции справа от двоеточия. В примере устанавливаемое имя пакета `example-text-tools` отличается от импортируемого имени `example_text_tools` |
| `input_schema` | JSON Schema Draft 2020-12 с корнем `"type": "object"`. Пример требует строку `text` и отклоняет лишние поля. Для переиспользования схем допустимы ссылки внутри JSON-документа, например `#/$defs/input` |

При запуске сервер проверяет манифест и схему. Импорт Python-функции происходит
при вызове инструмента, поэтому успешный `tools/list` сам по себе не проверяет,
что зависимости обработчика установлены.

## 2. Установите пакет в окружение сервера

Если у вас исходники из примера и машина может получить зависимости сборки,
выполните команду ниже. Для уже готового wheel передайте его абсолютный путь
вместо `"$MCP_TOOL_SRC"`.

```bash
"$MCP_VENV/bin/python" -m pip install "$MCP_TOOL_SRC"
"$MCP_VENV/bin/python" -m pip check
```

Для установки без сети на подключённой машине соберите wheel и загрузите
зависимости под Python, ОС и архитектуру целевой машины. Например, для целевой
машины с Python 3.13 используйте Python 3.13 на машине сборки с той же платформой.
Затем перенесите каталог с wheels и JSON-манифест. Системные библиотеки или
исполняемые файлы, требуемые модулем, подготовьте по инструкции поставщика.

```bash
MCP_WHEELHOUSE="$HOME/mcp-tool-wheelhouse"
python3.13 -m pip wheel --wheel-dir "$MCP_WHEELHOUSE" "$MCP_TOOL_SRC"
```

На офлайн-машине укажите путь к перенесённому каталогу. Этот способ использует
локальные wheels для пакета и всех зависимостей.

```bash
MCP_WHEELHOUSE="$HOME/mcp-tool-wheelhouse"
"$MCP_VENV/bin/python" -m pip install --no-index --find-links "$MCP_WHEELHOUSE" \
  --only-binary=:all: 'example-text-tools==0.1.0'
"$MCP_VENV/bin/python" -m pip check
```

Перед запуском проверьте, что функция импортируется именно из окружения сервера.

```bash
"$MCP_VENV/bin/python" -c 'from example_text_tools.tools import normalize_text; assert callable(normalize_text)'
```

## 3. Подключите манифест в TOML

Скопируйте [examples/empty.toml](../../examples/empty.toml) в отдельный файл.
Если сервер уже настроен, используйте копию его текущего конфига и сохраните
действующие секции `[server]` и `[execution]`, полномочия и манифесты.

```bash
if [ ! -e "$MCP_CONFIG_DIR/mcp-tools.toml" ]; then
  cp "$MCP_REPO/examples/empty.toml" "$MCP_CONFIG_DIR/mcp-tools.toml"
fi
```

В новом файле удалите строку `modules = []` и добавьте блок `[[modules]]`.
Обновите верхнеуровневое поле `grants` до первой TOML-таблицы. Ниже показан
полный конфиг для примера. Его можно сохранить как
`~/mcp-config/mcp-tools.toml`.

```toml
config_version = 1
disabled_tools = []
grants = ["example.text.normalize"]

[[modules]]
manifest = "manifests/example-text-tools.json"

[server]
host = "127.0.0.1"
port = 8765
path = "/mcp"
backlog = 2048
keep_alive_seconds = 5
shutdown_timeout_seconds = 2
max_request_body_bytes = 4194304
log_tool_calls = true

[execution]
timeout_seconds = 10
max_concurrent_calls = 4
rate_per_second = 10
burst = 4
max_message_bytes = 1048576
terminate_grace_seconds = 0.5
```

Относительный путь `manifest` разрешается от каталога `mcp-tools.toml`.
Можно использовать и абсолютный путь. Для каждого дополнительного модуля
нужен свой блок `[[modules]]`. Несколько инструментов одного модуля можно
описать в массиве `tools` одного манифеста.

```toml
[[modules]]
manifest = "manifests/example-text-tools.json"

[[modules]]
manifest = "/opt/mcp/manifests/another-module.json"
```

Таблица `[[modules]]` принимает только поле `manifest`. Если модуль
использует собственный файл настроек, переменные окружения или каталог
данных, подготовьте их по инструкции модуля до запуска `mcp-core`.
Дочерний обработчик наследует окружение процесса сервера.

Чтобы временно отключить инструмент, добавьте его имя в верхнеуровневый
`disabled_tools`, например `disabled_tools = ["example_text_normalize"]`.
Сервер скроет его из каталога и отклонит вызовы по имени. Имя должно оставаться
зарегистрированным. При удалении манифеста уберите из `disabled_tools` имена из
этого манифеста.

`grants` применяется ко всем допущенным клиентам данного экземпляра.
Сервер передаёт этот список обработчику при каждом вызове, а обработчик
проверяет нужное полномочие. Отдельный процесс обработчика выполняется с
правами пользователя сервера. Подключайте пакеты, которым доверяете эти права.

## 4. Запустите сервер и вызовите инструмент

Если на этом порту уже работает прежний экземпляр, остановите его или
выберите другой `server.port`. Запустите сервер с подготовленным TOML.

```bash
"$MCP_VENV/bin/mcp-core" --config "$MCP_CONFIG_DIR/mcp-tools.toml"
```

Скопируйте `mcp_url` из строки, которую сервер выводит при запуске.
Для примера это `http://127.0.0.1:8765/mcp`. В MCP-клиенте выберите
транспорт Streamable HTTP, запросите список инструментов и вызовите
`example_text_normalize` с аргументом `{"text": "  Пример   текста  "}`.

Следующая проверка выполняет обе операции из второго терминала. При изменении
адреса или порта подставьте URL из stdout сервера.

```bash
MCP_VENV="$HOME/mcp-core-venv"
MCP_URL="http://127.0.0.1:8765/mcp"
"$MCP_VENV/bin/python" - "$MCP_URL" <<'PY_MCP'
import asyncio
import sys

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client


async def main():
    """Проверить публикацию инструмента и результат реального вызова."""
    url = sys.argv[1]
    async with httpx2.AsyncClient(trust_env=False, timeout=15) as http:
        async with Client(streamable_http_client(url, http_client=http), cache=None) as client:
            name = "example_text_normalize"
            catalog = await client.list_tools()
            if name not in {tool.name for tool in catalog.tools}:
                raise SystemExit(f"Инструмент {name} отсутствует в каталоге")

            result = await client.call_tool(name, {"text": "  Пример   текста  "})
            if result.is_error or result.structured_content != {"text": "Пример текста"}:
                raise SystemExit(f"Некорректный результат MCP: {result.content}")
            print(result.structured_content)


asyncio.run(main())
PY_MCP
```

Ожидаемый результат.

```text
{'text': 'Пример текста'}
```

Сервер читает TOML и манифесты при запуске. После их изменения перезапустите
экземпляр и снова запросите каталог.

## 5. Проверьте конфигурацию при сбое

| Симптом | Что проверить |
|---|---|
| Сервер не запускается после изменения TOML | Запустите его в переднем плане и прочитайте stderr. Проверьте путь к манифесту, `contract_version`, JSON Schema и отсутствие повторов `module_id` и имён инструментов |
| Инструмент отсутствует в каталоге | Сверьте профиль, переданный через `--config`, соответствующий `[[modules]]` и `disabled_tools`. Проверьте, что клиент подключён к новому экземпляру |
| Вызов возвращает `invalid_arguments` | Проверьте обязательные поля, типы и ограничения `input_schema`, а также размер сообщения |
| Вызов возвращает `permission_denied` | Сверьте имя полномочия в `grants` и в проверке `context.grants` внутри обработчика |
| Вызов возвращает `handler_error` | Проверьте импорт функции и зависимости через Python из `MCP_VENV`. Убедитесь, что функция синхронная и возвращает сериализуемый словарь в пределах лимита |
| Вызов возвращает `tool_timeout`, `busy` или `rate_limited` | Проверьте длительность операции и относящиеся к ней значения в секции `[execution]` |

При `server.log_tool_calls = true` сервер пишет итоговые коды в stderr. Вывод
дочернего обработчика перенаправляется, поэтому для разбора ошибки импорта
или реализации воспроизведите вызов в том же Python-окружении отдельно.

[Контракт модуля v1](contracts/module-v1.md) · [Настройки сервера и HTTP](contracts/server-mcp.md)
