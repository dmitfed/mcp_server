"""Общие результаты разбора до присвоения ID и записи в SQLite."""

from dataclasses import dataclass, field
import json


@dataclass(frozen=True)
class Representation:
    """Физические байты, тип MIME и назначение одного представления."""

    role: str
    mime: str
    data: bytes

    @classmethod
    def structured(cls, document: dict) -> "Representation":
        """Упаковать таблицу, формулу или метаданные в переносимый UTF-8 JSON."""
        payload = json.dumps(document, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        return cls("structured", "application/json", payload)

    @classmethod
    def text(cls, value: str) -> "Representation":
        """Сохранить нормализованный текст в отдельном читаемом представлении."""
        return cls("text", "text/plain; charset=utf-8", value.encode("utf-8"))


@dataclass(frozen=True)
class Material:
    """Извлечённый фрагмент с координатами и доступными физическими представлениями."""

    kind: str
    location: dict
    text: str | None = None
    representations: tuple[Representation, ...] = ()
    facts: dict = field(default_factory=dict)
    issues: tuple[str, ...] = ()
    code: dict = field(default_factory=dict)
    symbol_id: str | None = None
