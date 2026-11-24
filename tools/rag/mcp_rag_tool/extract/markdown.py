"""Извлечение TXT, GFM-таблиц, LaTeX и локальных изображений Markdown."""

from bisect import bisect_right
from collections.abc import Iterable
import mimetypes
from pathlib import PurePosixPath
import posixpath
import re
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin

from .material import Material, Representation


_TEXT_LIMIT = 8000
_IMAGE_LABEL = re.compile(r"!\[[^\]]*\](?:\([^\n]*?\)|\[[^\]]*\])")


def _parser() -> MarkdownIt:
    """Создать GFM-совместимый синтаксический разбор без исполнения HTML."""
    return MarkdownIt("commonmark", {"html": False}).enable("table").use(dollarmath_plugin)


def _source(data: bytes) -> tuple[str, bytes, list[int]]:
    """Нормализовать необязательную BOM и построить карту начал строк."""
    binary = data.removeprefix(b"\xef\xbb\xbf")
    content = binary.decode("utf-8")
    lines = [0, *(match.end() for match in re.finditer(rb"\n", binary))]
    return content, binary, lines


def _target(file: str, link: str) -> str | None:
    """Разрешить ссылку относительно исходника, оставляя её в корне корпуса."""
    try:
        parsed = urlsplit(link)
        path = unquote(parsed.path, encoding="utf-8", errors="strict")
    except (ValueError, UnicodeError):
        return None
    if (parsed.scheme or parsed.netloc or parsed.query or path.startswith("/") or not path
            or "\x00" in path or "\\" in path):
        return None
    relative = posixpath.normpath(posixpath.join(str(PurePosixPath(file).parent), path))
    if relative in (".", "..") or relative.startswith("../") or len(relative) > 1024:
        return None
    return relative


def discover_images(file: str, data: bytes) -> tuple[str, ...]:
    """Найти локальные ресурсы по дереву Markdown для включения в снимок."""
    content, _, _ = _source(data)
    found = set()
    for token in _parser().parse(content):
        for child in token.children or ():
            if child.type == "image" and (path := _target(file, child.attrGet("src") or "")) is not None:
                found.add(path)
    return tuple(sorted(found))


def _location(starts: list[int], left: int, right: int) -> dict:
    """Преобразовать полуоткрытый байтовый диапазон в локатор с номерами строк."""
    return {"start_line": bisect_right(starts, left), "end_line": bisect_right(starts, max(left, right - 1)),
            "start_byte": left, "end_byte": right}


def _text(binary: bytes, starts: list[int], left: int, right: int) -> Iterable[Material]:
    """Отдать читаемые фрагменты, сохраняя исходные строки, отступы и Unicode."""
    while left < right:
        stop = min(left + _TEXT_LIMIT, right)
        if stop < right:
            newline = binary.rfind(b"\n", left, stop)
            if newline >= left:
                stop = newline + 1
            else:
                while binary[stop] & 0xC0 == 0x80:
                    stop -= 1
        text = binary[left:stop].decode("utf-8")
        if text.strip():
            yield Material("text", _location(starts, left, stop), text, (Representation.text(text),))
        left = stop


def _bounds(token, starts: list[int], size: int) -> tuple[int, int]:
    """Перевести диапазон строк из MarkdownIt в байты нормализованного источника."""
    first, end = token.map
    return starts[first], starts[end] if end < len(starts) else size


def _table(tokens, location: dict) -> Material:
    """Сохранить порядок строк, заголовки, текст и диапазон каждой GFM-ячейки."""
    row = column = 0
    header = False
    cells = []
    for token in tokens:
        if token.type == "tr_open":
            row += 1
            column = 0
        elif token.type in ("th_open", "td_open"):
            column += 1
            header = token.type == "th_open"
        elif token.type == "inline":
            value = "".join(child.content for child in token.children or ()
                            if child.type in ("text", "code_inline", "math_inline"))
            cells.append({"row_start": row, "row_end": row, "column_start": column, "column_end": column,
                          "header": header, "text": value})
    facts = {"row_count": row, "column_count": max((cell["column_end"] for cell in cells), default=0), "cells": cells}
    description = "\n".join(cell["text"] for cell in cells)
    return Material("table", location, description, (Representation.structured(facts),), facts)


def _formula(latex: str, placement: str, location: dict) -> Material:
    """Записать LaTeX как структурированное и читаемое представление формулы."""
    facts = {"latex": latex, "placement": placement}
    return Material("formula", location, latex, (Representation.structured(facts), Representation.text(latex)), facts)


def _image(file: str, token, location: dict, resources: dict[str, bytes | None]) -> Material:
    """Присоединить байты того же снимка или сохранить замечание о пропуске."""
    path = _target(file, token.attrGet("src") or "")
    data = resources.get(path) if path is not None else None
    alt = token.content.strip()
    facts = {"alt": alt}
    if path is None or data is None:
        issue = "external_attachment" if path is None else "missing_attachment"
        return Material("image", location, alt or None, facts=facts, issues=(issue,))
    mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
    return Material("image", location, alt or None, (Representation("original", mime, data),), facts)


def extract_markdown(file: str, data: bytes, resources: dict[str, bytes | None]) -> list[Material]:
    """Извлечь из дерева текстовые части, формулы, таблицы и изображения."""
    content, binary, starts = _source(data)
    tokens = _parser().parse(content)
    materials = []
    table_start = None
    seen_text = set()
    for index, token in enumerate(tokens):
        if token.type == "table_open":
            table_start = index
            continue
        if token.type == "table_close":
            area = _bounds(tokens[table_start], starts, len(binary))
            materials.append(_table(tokens[table_start:index], _location(starts, *area)))
            table_start = None
            continue
        if table_start is not None or token.map is None:
            continue
        left, right = _bounds(token, starts, len(binary))
        if token.type in ("math_block", "math_block_label"):
            materials.append(_formula(token.content.strip(), "display", _location(starts, left, right)))
        elif token.type in ("inline", "fence", "code_block"):
            inline_text = any(
                child.content.strip() for child in token.children or ()
                if child.type in ("text", "code_inline")
            )
            if (token.type != "inline" or inline_text) and (left, right) not in seen_text:
                materials.extend(_text(binary, starts, left, right))
                seen_text.add((left, right))
            cursor = left
            chunk = binary[left:right].decode("utf-8")
            image_matches = iter(_IMAGE_LABEL.finditer(chunk))
            for child in token.children or ():
                if child.type == "math_inline":
                    needle = (child.markup + child.content + child.markup).encode("utf-8")
                    exact = binary.find(needle, cursor, right)
                    area = (exact, exact + len(needle)) if exact >= 0 else (left, right)
                    cursor = max(cursor, area[1])
                    materials.append(_formula(child.content, "inline", _location(starts, *area)))
                elif child.type == "image":
                    match = next(image_matches, None)
                    area = (left, right) if match is None else (
                        left + len(chunk[:match.start()].encode()), left + len(chunk[:match.end()].encode()),
                    )
                    materials.append(_image(file, child, _location(starts, *area), resources))
    return sorted(materials, key=lambda item: item.location["start_byte"])


def extract_text(data: bytes) -> list[Material]:
    """Подготовить фрагменты TXT со смещениями в UTF-8 без BOM."""
    _, binary, starts = _source(data)
    return list(_text(binary, starts, 0, len(binary)))
