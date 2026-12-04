"""HTTP-граница Streamable HTTP и команда запуска `mcp-core`."""

import argparse
import asyncio
from contextlib import ExitStack
from datetime import UTC, datetime
from importlib.metadata import version
import json
import logging
from pathlib import Path
import socket
import sys

from mcp.server.lowlevel import Server
from mcp.server.transport_security import TransportSecuritySettings
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool
import uvicorn

from .configuration import Configuration, ConfigurationError, ServerSettings, load_configuration
from .execution import Executor
from .registry import RegisteredTool, load_registry


PACKAGE = "mcp-offline-core"
TOOL_ERRORS = {
    "invalid_arguments": "Invalid tool arguments",
    "permission_denied": "Tool permission denied",
    "handler_error": "Tool handler failed",
    "tool_timeout": "Tool execution timed out",
    "busy": "All tool execution slots are busy",
    "rate_limited": "Tool call rate limit exceeded",
}


def make_http_app(server: Server, settings: ServerSettings, transport_security: TransportSecuritySettings):
    """Создать ASGI-приложение SDK для MCP по пути из конфигурации.

    Режим без серверных сессий подходит проверочному хосту, а JSON-ответы
    позволяют ему получать результат вызова одним JSON-документом.
    """
    return server.streamable_http_app(
        streamable_http_path=settings.path,
        stateless_http=True,
        json_response=True,
        max_request_body_size=settings.max_request_body_bytes,
        transport_security=transport_security,
    )


def _request_boundary(app, allowed_hosts: set[bytes]):
    """Обернуть приложение проверкой HTTP-заголовков до разбора MCP-запроса."""

    async def guarded(scope, receive, send):
        """Пропустить служебные события ASGI и отфильтровать HTTP-запросы.

        Для HTTP требуется ровно один разрешённый `Host`. Наличие `Origin`,
        в том числе с пустым значением, приводит к ответу 403. При отказе
        тело запроса не читается.
        """
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        headers = scope["headers"]
        hosts = [value for name, value in headers if name == b"host"]
        if len(hosts) != 1 or hosts[0].lower() not in allowed_hosts:
            status = 421
        elif any(name == b"origin" for name, _ in headers):
            status = 403
        else:
            # Имена DNS нечувствительны к регистру, а SDK сверяет Host как строку.
            if hosts[0] != hosts[0].lower():
                scope = {**scope, "headers": [
                    (name, value.lower() if name == b"host" else value) for name, value in headers
                ]}
            await app(scope, receive, send)
            return
        await send({"type": "http.response.start", "status": status, "headers": [(b"content-length", b"0")]})
        await send({"type": "http.response.body", "body": b""})

    return guarded


def _call_record(name: str | None, start: float, code: str) -> None:
    """Записать одну JSON-строку о вызове в stderr.

    Время события берётся по UTC, а длительность по монотонным часам цикла.
    Вызывающий обработчик передаёт только зарегистрированное имя и фиксированный
    код, чтобы в журнал не попали аргументы, результат или текст исключения.
    """
    record = {
        "time": datetime.now(UTC).isoformat(),
        "duration_ms": round((asyncio.get_running_loop().time() - start) * 1000, 3),
        "status": "ok" if code == "ok" else "error",
        "code": code,
    }
    if name is not None:
        record["tool"] = name
    print(json.dumps(record), file=sys.stderr, flush=True)


def _make_server(config: Configuration, registry: dict[str, RegisteredTool], executor: Executor) -> Server:
    """Связать MCP SDK с каталогом и диспетчером вызовов одного экземпляра.

    Каталог формируется один раз из проверенного реестра. Сортировка фиксирует
    порядок публикации, а исключение отключённых имён действует и для вызовов.
    """
    enabled = {name: registry[name] for name in sorted(registry) if name not in config.disabled_tools}

    async def list_tools(_context, _params):
        """Опубликовать имена, описания и входные схемы доступных инструментов."""
        return ListToolsResult(tools=[
            Tool(name=tool.name, description=tool.description, inputSchema=tool.schema)
            for tool in enabled.values()
        ])

    def input_schema(name):
        """Передать SDK схему доступного инструмента для проверки заголовков MCP."""
        tool = enabled.get(name)
        return tool.schema if tool is not None else None

    async def call_tool(_context, params):
        """Проверить доступность инструмента и аргументы, затем выполнить вызов.

        Неизвестное или отключённое имя даёт ошибку JSON-RPC. Нарушение
        схемы и ошибки исполнения возвращаются результатом MCP с `isError`.
        Успешный объект передаётся клиенту и как структура, и как JSON-текст.
        """
        start = asyncio.get_running_loop().time()
        tool = enabled.get(params.name)
        if tool is None:
            if config.server.log_tool_calls:
                registered_name = params.name if params.name in registry else None
                _call_record(registered_name, start, "unknown_tool")
            raise MCPError(code=-32602, message="Unknown or disabled tool")

        arguments = params.arguments if params.arguments is not None else {}
        try:
            valid = tool.validator.is_valid(arguments)
        except (ValueError, RecursionError):
            valid = False
        if valid:
            # Полномочия берутся из конфигурации оператора, аргументы приходят от клиента.
            result = await executor.call(tool.handler, arguments, config.grants)
        else:
            result = "invalid_arguments"
        if config.server.log_tool_calls:
            _call_record(tool.name, start, result if isinstance(result, str) else "ok")
        if isinstance(result, str):
            return CallToolResult(content=[TextContent(type="text", text=TOOL_ERRORS[result])], isError=True)

        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(result, ensure_ascii=True, allow_nan=False))],
            structuredContent=result,
        )

    return Server(
        PACKAGE, version=version(PACKAGE), on_list_tools=list_tools,
        get_tool_input_schema=input_schema, on_call_tool=call_tool,
    )


async def _serve(listener: socket.socket, config: Configuration, registry: dict[str, RegisteredTool]) -> int:
    """Запустить Uvicorn на уже привязанном сокете и дождаться освобождения исполнителей.

    Допустимый `Host` строится из фактического порта, выделенного сокету.
    Запись `mcp_url` сообщает адрес клиенту. Готовность приложения клиент
    подтверждает отдельным запросом discovery.
    """
    port = listener.getsockname()[1]
    settings = config.server
    address = f"{settings.advertised_host}:{port}"
    # Для стандартного порта HTTP клиент вправе опустить порт в заголовке Host.
    hosts = [address, settings.advertised_host] if port == 80 else [address]
    security = TransportSecuritySettings(allowed_hosts=hosts, allowed_origins=[])
    executor = Executor(config.execution)
    server = _make_server(config, registry, executor)
    app = _request_boundary(make_http_app(server, settings, security), {host.encode() for host in hosts})
    http_config = uvicorn.Config(
        app, host=str(settings.host), port=port, proxy_headers=False, access_log=False, log_config=None,
        lifespan="on", backlog=settings.backlog, timeout_keep_alive=settings.keep_alive_seconds,
        timeout_graceful_shutdown=settings.shutdown_timeout_seconds,
    )
    runner = uvicorn.Server(http_config)
    print(json.dumps({"mcp_url": f"http://{address}{settings.path}"}), flush=True)
    try:
        await runner.serve(sockets=[listener])
    finally:
        await executor.aclose()
    if not runner.started:
        print("MCP HTTP server startup failed", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    """Прочитать параметры CLI, загрузить реестр и запустить HTTP-сервер.

    Конфигурация целиком проверяется до привязки к указанному адресу.
    Ошибка конфигурации или привязки даёт сообщение в stderr и код выхода 1.
    """
    parser = argparse.ArgumentParser(prog="mcp-core")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--version", action="version", version=version(PACKAGE))
    arguments = parser.parse_args()
    # Подавляем журналы библиотек, оставляя фиксированные сообщения CLI и записи о вызовах.
    logging.disable(logging.CRITICAL)
    try:
        config = load_configuration(arguments.config)
        registry = load_registry(config)
    except ConfigurationError as error:
        print(f"mcp-core: {error}", file=sys.stderr)
        return 1

    settings = config.server
    family = socket.AF_INET6 if settings.host.version == 6 else socket.AF_INET
    with ExitStack() as resources:
        try:
            listener = resources.enter_context(socket.socket(family, socket.SOCK_STREAM))
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            # Семейство в конфиге определяет, какой трафик принимает сокет.
            if family == socket.AF_INET6:
                listener.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            listener.bind((str(settings.host), settings.port))
        except OSError:
            print(f"mcp-core: cannot bind {str(settings.host)!r} on port {settings.port}", file=sys.stderr)
            return 1
        try:
            return asyncio.run(_serve(listener, config, registry))
        except KeyboardInterrupt:
            return 0
