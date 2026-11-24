"""Общий HTTP-транспорт локальных служб с абсолютным монотонным дедлайном."""

import asyncio
import json
from time import monotonic

import httpx2

from .config import local_http_client


_MAX_RESPONSE_BYTES = 16 * 1024 * 1024


class LocalHTTPError(RuntimeError):
    """Безопасная ошибка локального HTTP без URL, заголовков и исходного ответа."""


async def _exchange(
    origin: str, method: str, path: str, deadline: float, payload: dict | None,
    headers: dict[str, str] | None, allow_not_found: bool,
) -> dict | None:
    """Ограничить всю попытку, включая получение тела, единым дедлайном."""
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise LocalHTTPError("http_deadline")
    try:
        async with asyncio.timeout(remaining), local_http_client(origin, headers=headers) as client:
            async with client.stream(method, path, json=payload, timeout=None) as response:
                if allow_not_found and response.status_code == 404:
                    return None
                if not response.is_success:
                    raise LocalHTTPError("http_status")
                body = bytearray()
                async for chunk in response.aiter_bytes(64 * 1024):
                    body.extend(chunk)
                    if len(body) > _MAX_RESPONSE_BYTES:
                        raise LocalHTTPError("http_response_budget")
        result = json.loads(body)
        if not isinstance(result, dict):
            raise LocalHTTPError("http_response_shape")
    except TimeoutError:
        raise LocalHTTPError("http_deadline") from None
    except (httpx2.HTTPError, ValueError, UnicodeError, RecursionError):
        raise LocalHTTPError("http_response_invalid") from None
    if monotonic() >= deadline:
        raise LocalHTTPError("http_deadline")
    return result


def request_json(
    origin: str, method: str, path: str, deadline: float, *, payload: dict | None = None,
    headers: dict[str, str] | None = None, allow_not_found: bool = False,
) -> dict | None:
    """Выполнить запрос из синхронного обработчика MCP или локальной CLI.

    Принимается только относительный путь от origin. Таймаут действует
    на всю сетевую операцию, даже если ответ приходит частями.
    """
    if not path.startswith("/") or path.startswith("//") or "\\" in path:
        raise LocalHTTPError("http_path")
    return asyncio.run(_exchange(origin, method, path, deadline, payload, headers, allow_not_found))
