"""Загрузка и валидация операторской конфигурации MCP-сервера."""

from dataclasses import dataclass
from ipaddress import IPv4Address, IPv6Address, ip_address
from pathlib import Path
import re
import sys
import tomllib


class ConfigurationError(ValueError):
    """Ошибка конфигурации с сообщением для диагностики запуска."""


@dataclass(frozen=True)
class ServerSettings:
    """Сетевой endpoint, параметры HTTP-сервера и ведение журнала вызовов."""

    host: IPv4Address | IPv6Address
    port: int
    advertised_host: str
    path: str
    backlog: int
    keep_alive_seconds: int
    shutdown_timeout_seconds: int
    max_request_body_bytes: int
    log_tool_calls: bool


@dataclass(frozen=True)
class ExecutionSettings:
    """Ограничения диспетчера и общий лимит канала с дочерним процессом."""

    timeout_seconds: float
    max_concurrent_calls: int
    rate_per_second: float
    burst: int
    max_message_bytes: int
    terminate_grace_seconds: float


@dataclass(frozen=True)
class Configuration:
    """Проверенные настройки экземпляра, пути манифестов и полномочия оператора."""

    server: ServerSettings
    execution: ExecutionSettings
    manifests: tuple[Path, ...]
    disabled_tools: frozenset[str]
    grants: frozenset[str]


_DNS_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_HTTP_PATH = re.compile(r"/(?:[A-Za-z0-9_.~-]+(?:/[A-Za-z0-9_.~-]+)*)?")


def _string_list(value: object, field: str) -> frozenset[str]:
    """Проверить список непустых строк и подготовить множество для сравнения имён."""
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ConfigurationError(f"{field} must be a list of nonempty strings")
    return frozenset(value)


def _table(config: dict, name: str, required: set[str], optional: set[str]) -> dict:
    """Проверить таблицу и явно сообщить об отсутствующих или неизвестных полях."""
    table = config.get(name)
    if not isinstance(table, dict):
        raise ConfigurationError(f"[{name}] configuration table is required")
    if unknown := table.keys() - required - optional:
        raise ConfigurationError(f"unexpected field in [{name}]: {min(unknown)!r}")
    if missing := required - table.keys():
        raise ConfigurationError(f"{name}.{min(missing)} is required")
    return table


def _integer(value: object, field: str, *, minimum: int, maximum: int) -> int:
    """Проверить целочисленный параметр в диапазоне, который принимает его потребитель."""
    if type(value) is not int or not minimum <= value <= maximum:
        raise ConfigurationError(f"{field} must be an integer between {minimum} and {maximum}")
    return value


def _positive_number(value: object, field: str) -> float:
    """Принять положительное число, которое можно передать в таймер или лимитер."""
    if type(value) not in (int, float) or not 0 < value <= sys.float_info.max:
        raise ConfigurationError(f"{field} must be positive and finite")
    return float(value)


def _ip_address(value: object) -> IPv4Address | IPv6Address:
    """Разобрать IP без порта, IPv6-скобок и локального идентификатора зоны."""
    if not isinstance(value, str) or "%" in value:
        raise ValueError("expected an IP address without a scope ID")
    return ip_address(value)


def _advertised_host(value: object) -> str:
    """Подготовить клиентский хост в формате URL и HTTP Host."""
    try:
        address = _ip_address(value)
    except ValueError:
        if isinstance(value, str) and value.isascii() and len(value) <= 253:
            hostname = value.lower()
            if all(_DNS_LABEL.fullmatch(label) for label in hostname.split(".")):
                return hostname
        raise ConfigurationError("server.advertise_host must be an IP address or a DNS name") from None
    if address.is_unspecified or address.is_multicast:
        raise ConfigurationError("server.advertise_host must identify a reachable host")
    return f"[{address}]" if address.version == 6 else str(address)


def _server_settings(config: dict) -> ServerSettings:
    """Проверить обязательные настройки HTTP и вычислить клиентское имя хоста."""
    table = _table(config, "server", {
        "host", "port", "path", "backlog", "keep_alive_seconds",
        "shutdown_timeout_seconds", "max_request_body_bytes", "log_tool_calls",
    }, {"advertise_host"})
    try:
        host = _ip_address(table["host"])
    except ValueError:
        raise ConfigurationError("server.host must be an IPv4 or IPv6 address") from None
    if host.is_multicast:
        raise ConfigurationError("server.host must be a unicast or wildcard address")
    if host.is_unspecified and "advertise_host" not in table:
        raise ConfigurationError("server.advertise_host is required when server.host is a wildcard address")
    path = table["path"]
    if not isinstance(path, str) or not _HTTP_PATH.fullmatch(path) or {".", ".."} & set(path.split("/")):
        raise ConfigurationError("server.path must be an absolute HTTP path with literal segments")
    if type(table["log_tool_calls"]) is not bool:
        raise ConfigurationError("server.log_tool_calls must be a boolean")
    return ServerSettings(
        host=host,
        port=_integer(table["port"], "server.port", minimum=0, maximum=65535),
        advertised_host=_advertised_host(table.get("advertise_host", str(host))),
        path=path,
        backlog=_integer(table["backlog"], "server.backlog", minimum=1, maximum=2**31 - 1),
        keep_alive_seconds=_integer(
            table["keep_alive_seconds"], "server.keep_alive_seconds", minimum=0, maximum=sys.maxsize,
        ),
        shutdown_timeout_seconds=_integer(
            table["shutdown_timeout_seconds"], "server.shutdown_timeout_seconds", minimum=0, maximum=sys.maxsize,
        ),
        max_request_body_bytes=_integer(
            table["max_request_body_bytes"], "server.max_request_body_bytes", minimum=1, maximum=sys.maxsize,
        ),
        log_tool_calls=table["log_tool_calls"],
    )


def _execution_settings(config: dict) -> ExecutionSettings:
    """Проверить лимиты планирования, межпроцессного обмена и остановки обработчиков."""
    table = _table(config, "execution", {
        "timeout_seconds", "max_concurrent_calls", "rate_per_second",
        "burst", "max_message_bytes", "terminate_grace_seconds",
    }, set())
    return ExecutionSettings(
        timeout_seconds=_positive_number(table["timeout_seconds"], "execution.timeout_seconds"),
        max_concurrent_calls=_integer(
            table["max_concurrent_calls"], "execution.max_concurrent_calls", minimum=1, maximum=sys.maxsize,
        ),
        rate_per_second=_positive_number(table["rate_per_second"], "execution.rate_per_second"),
        burst=_integer(table["burst"], "execution.burst", minimum=1, maximum=sys.maxsize),
        max_message_bytes=_integer(
            table["max_message_bytes"], "execution.max_message_bytes", minimum=1, maximum=sys.maxsize - 1,
        ),
        terminate_grace_seconds=_positive_number(table["terminate_grace_seconds"], "execution.terminate_grace_seconds"),
    )


def load_configuration(path: Path) -> Configuration:
    """Прочитать TOML v1 и проверить настройки до открытия сетевого сокета.

    Относительные пути манифестов отсчитываются от каталога конфига.
    Значения ограничений и адреса берутся из файла оператора.
    """
    try:
        with path.open("rb") as stream:
            config = tomllib.load(stream)
    except OSError:
        raise ConfigurationError(f"cannot read configuration {str(path)!r}") from None
    except (ValueError, UnicodeError):
        raise ConfigurationError(f"invalid TOML in configuration {str(path)!r}") from None

    version = config.get("config_version")
    if type(version) is not int or version != 1:
        raise ConfigurationError("config_version must be 1")
    if config.keys() - {"config_version", "modules", "disabled_tools", "grants", "server", "execution"}:
        raise ConfigurationError("unexpected top-level configuration field")

    modules = config.get("modules", [])
    if not isinstance(modules, list):
        raise ConfigurationError("modules must be a list")
    manifests = []
    for index, module in enumerate(modules):
        if not isinstance(module, dict) or module.keys() != {"manifest"}:
            raise ConfigurationError(f"modules[{index}] must specify a manifest")
        filename = module["manifest"]
        if not isinstance(filename, str) or not filename.strip() or "\x00" in filename:
            raise ConfigurationError(f"modules[{index}].manifest must be a path")
        manifests.append(path.absolute().parent / filename)

    return Configuration(
        server=_server_settings(config),
        execution=_execution_settings(config),
        manifests=tuple(manifests),
        disabled_tools=_string_list(config.get("disabled_tools", []), "disabled_tools"),
        grants=_string_list(config.get("grants", []), "grants"),
    )
