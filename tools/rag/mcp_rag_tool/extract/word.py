"""Безопасное извлечение частей DOCX и исходных формульных потоков DOC."""

from collections.abc import Callable, Iterator
from dataclasses import replace
from io import BytesIO
import mimetypes
import posixpath
import re
from struct import unpack_from, error as StructError
from time import monotonic
from xml.etree.ElementTree import Element, tostring
from zipfile import BadZipFile, ZipFile

from defusedxml.ElementTree import fromstring
from defusedxml.common import DefusedXmlException
import olefile

from .material import Material, Representation
from .office_runtime import convert_word_snapshot


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_V = "{urn:schemas-microsoft-com:vml}"
_O = "{urn:schemas-microsoft-com:office:office}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_PARTS = re.compile(r"word/(?:document|header\d+|footer\d+|footnotes|endnotes)\.xml")
_MATH_TYPES = ("equation", "mathtype")
_NATIVE_STREAMS = ("equation native", "package_stream")


class WordError(RuntimeError):
    """Сбой чтения Word с кодом, пригодным для отчёта индексации."""


def _xml(data: bytes) -> Element:
    """Прочитать XML без DTD, сущностей и внешних ссылок."""
    return fromstring(data, forbid_dtd=True)


def _archive_names(archive: ZipFile, limit: int) -> set[str]:
    """Ограничить суммарный объём частей и отвергнуть неоднозначные имена ZIP."""
    names = set()
    total = 0
    for entry in archive.infolist():
        name = entry.filename
        elements = name.rstrip("/").split("/")
        if any(part in ("", ".", "..") for part in elements) or "\\" in name or name in names:
            raise WordError("word_package_path")
        total += entry.file_size
        if total > limit:
            raise WordError("word_package_budget")
        names.add(name)
    if "word/document.xml" not in names:
        raise WordError("word_main_part_missing")
    return names


def _relationship_map(archive: ZipFile, names: set[str], part: str) -> dict[str, tuple[str, str]]:
    """Сопоставить ID отношений с существующими внутренними частями пакета."""
    parent, filename = posixpath.split(part)
    relation_part = f"{parent}/_rels/{filename}.rels"
    if relation_part not in names:
        return {}
    links = {}
    for node in _xml(archive.read(relation_part)):
        relationship_id = node.get("Id")
        target = node.get("Target", "")
        if not relationship_id or not target or node.get("TargetMode", "").casefold() == "external":
            continue
        path = posixpath.normpath(target.lstrip("/") if target.startswith("/") else posixpath.join(parent, target))
        if path in names and not path.endswith("/"):
            links[relationship_id] = (path, node.get("Type", "").rsplit("/", 1)[-1])
    return links


def _word_text(node: Element) -> str:
    """Соединить текстовые элементы Word, включая табуляции и разрывы строки."""
    pieces = []
    for child in node.iter():
        if child.tag == _W + "t":
            pieces.append(child.text or "")
        elif child.tag == _W + "tab":
            pieces.append("\t")
        elif child.tag in (_W + "br", _W + "cr"):
            pieces.append("\n")
    return "".join(pieces)


def _table(node: Element, location: dict) -> Material:
    """Восстановить диапазоны ячеек, включая gridSpan и продолжения vMerge."""
    row_count = 0
    column_count = 0
    cells = []
    active: dict[int, dict] = {}
    issues = []
    for row_count, row in enumerate(node.findall(_W + "tr"), start=1):
        previous, active = active, {}
        before = row.find(f"{_W}trPr/{_W}gridBefore")
        column = int(before.get(_W + "val", "0")) + 1 if before is not None else 1
        header = row.find(f"{_W}trPr/{_W}tblHeader") is not None
        for cell in row.findall(_W + "tc"):
            properties = cell.find(_W + "tcPr")
            span_node = properties.find(_W + "gridSpan") if properties is not None else None
            span = max(1, int(span_node.get(_W + "val", "1"))) if span_node is not None else 1
            if span > 4096:
                raise WordError("word_table_budget")
            stop = column + span - 1
            vertical = properties.find(_W + "vMerge") if properties is not None else None
            text = "\n".join(_word_text(paragraph) for paragraph in cell.findall(_W + "p"))
            continued = vertical is not None and vertical.get(_W + "val", "continue") != "restart"
            preceding = previous.get(column)
            if continued and preceding is not None and preceding["column_end"] == stop:
                preceding["row_end"] = row_count
                if text.strip():
                    preceding["text"] += "\n" + text
                active[column] = preceding
            else:
                if continued:
                    issues.append("word_table_merge")
                item = {"row_start": row_count, "row_end": row_count, "column_start": column,
                        "column_end": stop, "header": header, "text": text}
                cells.append(item)
                if vertical is not None:
                    active[column] = item
            column = stop + 1
            column_count = max(column_count, stop)
    facts = {"row_count": row_count, "column_count": column_count, "cells": cells}
    text = "\n".join(item["text"] for item in cells)
    return Material("table", location, text, (Representation.structured(facts),), facts, tuple(dict.fromkeys(issues)))


def _link_bytes(archive: ZipFile, links: dict, key: str | None, role: str, expected: str) -> Representation | None:
    """Прочитать только часть, на которую ссылается отношение ожидаемого типа."""
    relation = links.get(key)
    if relation is None or relation[1] not in (expected, "package" if expected == "oleObject" else expected):
        return None
    path, _ = relation
    mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
    return Representation(role, mime, archive.read(path))


def _native_streams(data: bytes) -> list[tuple[list[str], bytes]]:
    """Сохранить нативные Equation Editor/MathType потоки OLE без декодирования объектов."""
    streams = []
    try:
        with olefile.OleFileIO(BytesIO(data)) as compound:
            has_word_document = compound.exists("WordDocument")
            for parts in compound.listdir(streams=True, storages=False):
                inside_pool = parts[0].casefold() == "objectpool" and len(parts) >= 3
                if parts[-1].casefold() not in _NATIVE_STREAMS or (has_word_document and not inside_pool):
                    continue
                with compound.openstream(parts) as stream:
                    payload = stream.read()
                streams.append((parts, payload))
    except OSError:
        return []
    return streams


def _field_cp(data: bytes) -> int | None:
    """Найти CP единственного поля EMBED в основном тексте Word 97–2003.

    FibRgFcLcb97 указывает Plcfld со смещениями CP. Позиция применяется
    только при однозначном соответствии единственному нативному объекту.
    """
    try:
        with olefile.OleFileIO(BytesIO(data)) as compound:
            with compound.openstream("WordDocument") as stream:
                fib = stream.read(2048)
            flags = unpack_from("<H", fib, 10)[0]
            short_count = unpack_from("<H", fib, 32)[0]
            long_offset = 34 + short_count * 2
            long_count = unpack_from("<H", fib, long_offset)[0]
            pair_count_offset = long_offset + 2 + long_count * 4
            if unpack_from("<H", fib, pair_count_offset)[0] < 17:
                return None
            offset, length = unpack_from("<II", fib, pair_count_offset + 2 + 16 * 8)
            if length < 10 or (length - 4) % 6:
                return None
            with compound.openstream("1Table" if flags & 0x0200 else "0Table") as stream:
                stream.seek(offset)
                table = stream.read(length)
            if len(table) != length:
                return None
            count = (length - 4) // 6
            records = table[4 * (count + 1):]
            found = [unpack_from("<I", table, index * 4)[0] for index in range(count)
                     if records[index * 2] & 0x1F == 0x13 and records[index * 2 + 1] == 58]
            return found[0] if len(found) == 1 else None
    except (OSError, ValueError, StructError):
        return None


def _omml(node: Element, location: dict, display: bool) -> Material:
    """Сохранить структурный OMML и строки математических токенов."""
    text = "".join(part.text or "" for part in node.iter(_M + "t")).strip()
    raw = tostring(node, encoding="utf-8")
    facts = {"notation": "omml", "placement": "display" if display else "inline", "tokens": text}
    return Material("formula", location, text or None, (Representation("structured", "application/xml", raw),), facts)


def _embedded(
    node: Element, archive: ZipFile, links: dict, location: dict, *, legacy: bool, field: bool,
    classify: Callable[[bytes, str], bool] | None, recognize: Callable[[bytes], str | None] | None,
) -> Material | None:
    """Извлечь исходное вложение, предпросмотр и распознанную структуру при наличии."""
    ole = node.find(f".//{_O}OLEObject")
    if ole is None and node.tag == _O + "OLEObject":
        ole = node
    image_node = node.find(f".//{_A}blip")
    if image_node is None:
        image_node = node.find(f".//{_V}imagedata")
    image_id = None if image_node is None else image_node.get(_R + "embed") or image_node.get(_R + "id")
    image = _link_bytes(archive, links, image_id, "preview" if ole is not None else "original", "image")
    alt = next((item.get("descr") for item in node.iter() if item.get("descr")), "")
    if ole is not None:
        prog_id = ole.get("ProgID", "")
        raw = _link_bytes(archive, links, ole.get(_R + "id"), "original", "oleObject")
        streams = _native_streams(raw.data) if raw is not None else []
        if not streams and not any(keyword in prog_id.casefold() for keyword in _MATH_TYPES):
            return Material("image", location, alt or None, (image,) if image else (), {"alt": alt},
                            ("unsupported_word_object",))
        source = (
            *((raw,) if raw else ()),
            *(Representation("original", "application/octet-stream", payload) for _, payload in streams),
            *((image,) if image else ()),
        )
        facts = {"notation": "ole", "program": prog_id, "object_id": ole.get("ObjectID")}
        latex = recognize(image.data) if image is not None and recognize is not None else None
        if latex:
            facts["latex"] = latex
            source += (Representation.structured({"latex": latex}),)
        issues = ("formula_preview_missing",) if image is None else ()
        return Material("formula", location, latex, source, facts, issues)
    if image is None:
        return Material("image", location, alt or None, facts={"alt": alt}, issues=("word_image_missing",))
    if legacy and not field and classify is not None and classify(image.data, image.mime):
        latex = recognize(image.data) if recognize is not None else None
        facts = {"notation": "raster", "latex": latex, "alt": alt}
        reps = (image, Representation.structured({"latex": latex})) if latex else (image,)
        issues = ("native_formula_absent",) if latex else ("native_formula_absent", "formula_unreadable")
        return Material("formula", location, latex, reps, facts, issues)
    return Material("image", location, alt or None, (image,), {"alt": alt})


def _objects(node: Element) -> Iterator[Element]:
    """Обходить дочерние объекты без повторной выдачи содержимого одной формулы."""
    if node.tag in (_M + "oMath", _M + "oMathPara", _W + "drawing", _W + "pict", _W + "object"):
        yield node
        return
    for child in node:
        yield from _objects(child)


def _blocks(root: Element) -> Iterator[Element]:
    """Пройти части документа, сохраняя порядок блоков и контейнеров."""
    if root.tag in (_W + "p", _W + "tbl", _M + "oMathPara"):
        yield root
        return
    for node in root:
        yield from _blocks(node)


def _read_docx(
    data: bytes, limit: int, deadline: float, legacy: bool, classify, recognize,
) -> list[Material]:
    """Пройти части OOXML, сохраняя локаторы блока и порядковые номера вложений."""
    materials = []
    try:
        with ZipFile(BytesIO(data)) as archive:
            names = _archive_names(archive, limit)
            parts = sorted((name for name in names if _PARTS.fullmatch(name)),
                           key=lambda value: (value != "word/document.xml", value))
            for part in parts:
                root = _xml(archive.read(part))
                links = _relationship_map(archive, names, part)
                for order, block in enumerate(_blocks(root), start=1):
                    if monotonic() >= deadline:
                        raise WordError("word_timeout")
                    location = {"part": part, "block": order}
                    if block.tag == _W + "tbl":
                        materials.append(_table(block, location))
                    elif block.tag == _W + "p" and (text := _word_text(block)).strip():
                        materials.append(Material("text", location, text, (Representation.text(text),)))
                    field = any(node.tag in (_W + "fldSimple", _W + "fldChar", _W + "instrText") for node in block.iter())
                    for index, node in enumerate(_objects(block), start=1):
                        anchor = {**location, "object": index}
                        if node.tag in (_M + "oMath", _M + "oMathPara"):
                            materials.append(_omml(node, anchor, node.tag == _M + "oMathPara"))
                        else:
                            item = _embedded(node, archive, links, anchor, legacy=legacy, field=field,
                                             classify=classify, recognize=recognize)
                            if item is not None:
                                materials.append(item)
    except (BadZipFile, DefusedXmlException, ValueError, OSError, SyntaxError, RuntimeError) as error:
        if isinstance(error, WordError):
            raise
        raise WordError("word_package_invalid") from None
    return materials


def extract_word(
    data: bytes, *, suffix: str, max_unpacked_bytes: int, deadline: float,
    classify: Callable[[bytes, str], bool] | None = None,
    recognize: Callable[[bytes], str | None] | None = None,
) -> list[Material]:
    """Извлечь Word напрямую из DOCX или через общий изолированный UNO для DOC."""
    if suffix not in (".doc", ".docx"):
        raise WordError("word_suffix")
    legacy = suffix == ".doc"
    native = _native_streams(data) if legacy else []
    if monotonic() >= deadline:
        raise WordError("word_timeout")
    converted = convert_word_snapshot(data, suffix=suffix, timeout=max(0.001, deadline - monotonic()),
                                      max_output_bytes=max_unpacked_bytes) if legacy else data
    materials = _read_docx(converted, max_unpacked_bytes, deadline, legacy, classify, recognize)
    if legacy and native:
        non_raster = [index for index, item in enumerate(materials)
                      if item.kind == "formula" and item.facts.get("notation") != "raster"]
        cp = _field_cp(data) if len(native) == 1 else None
        if len(native) == len(non_raster) == 1:
            index = non_raster[0]
            target = materials[index]
            parts, payload = native[0]
            if not any(rep.data == payload and rep.role == "original" for rep in target.representations):
                target = replace(target, representations=target.representations +
                                 (Representation("original", "application/octet-stream", payload),))
            facts = {**target.facts, "native_stream": "/".join(parts)}
            location = {**target.location, **({"character": cp} if cp is not None else {})}
            materials[index] = replace(target, facts=facts, location=location)
        else:
            for order, (parts, payload) in enumerate(native, start=1):
                if any(rep.data == payload and rep.role == "original" for item in materials for rep in item.representations):
                    continue
                location = {"part": "ObjectPool", "object": order, **({"character": cp} if cp is not None else {})}
                materials.append(Material("formula", location, representations=(
                    Representation("original", "application/octet-stream", payload),
                ), facts={"notation": "ole", "native_stream": "/".join(parts)}, issues=("formula_preview_missing",)))
    return materials
