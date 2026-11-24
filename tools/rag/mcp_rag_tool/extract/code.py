"""Структурное извлечение фрагментов Python, C, C++, Qt и Kotlin."""

from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from importlib import import_module
import json
from pathlib import PurePosixPath
import re
from uuid import UUID, uuid5
from xml.parsers import expat

from tree_sitter import Language, Node, Parser

from .material import Material, Representation


_LANGUAGES = {
    ".py": "python", ".c": "c", ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp",
    ".hxx": "cpp", ".qml": "qml", ".js": "javascript", ".ui": "qt-ui", ".kt": "kotlin", ".kts": "kotlin",
}
_IMPORTS = {"import", "import_statement", "import_from_statement", "ui_import", "preproc_include", "package_header"}
_CLASSES = {"class_definition", "class_declaration", "class_specifier", "struct_specifier", "union_specifier",
            "object_declaration", "enum_specifier"}
_FUNCTIONS = {"function_definition", "function_declaration", "generator_function_declaration"}
_NAMES = {"identifier", "field_identifier", "type_identifier", "namespace_identifier", "qualified_identifier",
          "operator_name", "destructor_name"}
_DECLARATIONS = {"declaration", "field_declaration", "lexical_declaration", "property_declaration",
                 "variable_declaration", "type_definition"}
_SCOPES = {"namespace_definition": "namespace", "ui_object_definition": "object"}
_CONTAINERS = {"template_declaration", "linkage_specification", "decorated_definition", "export_statement"}
_QT_SECTION = re.compile(rb"(?m)^([ \t]*)((?:public|protected|private)[ \t]+(?:Q_)?SLOTS|"
                         rb"(?:public|protected|private)[ \t]+slots|signals|Q_SIGNALS)([ \t]*:)")
_QT_OBJECT = re.compile(rb"(?m)^[ \t]*Q_OBJECT(?=[ \t]*\r?$)")


@dataclass(frozen=True)
class _Symbol:
    """Байтовая область декларации и метаданные дерева до разбиения на части."""

    start: int
    end: int
    node_type: str
    kind: str
    name: str
    scope: tuple[str, ...]
    header_end: int
    fallback: bool = False


def language_for(file: str, header_map: tuple[tuple[str, str], ...] = ()) -> str | None:
    """Выбрать грамматику по суффиксу и первому совпадению правила заголовка."""
    path = PurePosixPath(file)
    if path.suffix.lower() == ".h":
        return next((language for pattern, language in header_map if path.full_match(pattern)), "cpp")
    return _LANGUAGES.get(path.suffix.lower())


def _parse_buffer(source: bytes, language: str) -> bytes:
    """Нормализовать метки Qt для C++-грамматики с сохранением каждого байтового смещения."""
    if language != "cpp":
        return source

    def section(match: re.Match) -> bytes:
        """Заменить раздел Qt синтаксически обычным модификатором доступа."""
        label = match[2]
        modifier = label.split()[0] if b" " in label or b"\t" in label else b"public"
        return match[1] + modifier.ljust(len(label)) + match[3]

    source = _QT_SECTION.sub(section, source)
    return _QT_OBJECT.sub(lambda match: b" " * len(match[0]), source)


def _slice(source: bytes, node: Node) -> str:
    """Получить написание синтаксического узла из исходного UTF-8."""
    return source[node.start_byte:node.end_byte].decode("utf-8")


def _name(source: bytes, node: Node) -> str:
    """Найти имя декларации через именованные поля и вложенный declarator."""
    current = node
    while current is not None:
        if current.type in _NAMES:
            return _slice(source, current)
        direct = current.child_by_field_name("name") or current.child_by_field_name("type_name")
        if direct is not None:
            return _slice(source, direct)
        nested = current.child_by_field_name("declarator")
        if nested is None and current.type in _DECLARATIONS:
            nested = next((child for child in current.named_children if child.type in
                           ("variable_declarator", "variable_declaration")), None)
        current = nested
    return ""


def _has_declarator(node: Node, kind: str) -> bool:
    """Найти конкретный вид declarator без прохода по телу функции или выражению."""
    current = node.child_by_field_name("declarator")
    while current is not None:
        if current.type == kind:
            return True
        current = current.child_by_field_name("declarator")
    return False


def _classify(source: bytes, node: Node, scope_kind: str, qt_section: str) -> tuple[str, str]:
    """Определить вид символа из типа узла, модификаторов и раздела Qt."""
    node_type = node.type
    name = _name(source, node)
    if node_type in _CLASSES:
        return "class", name
    if node_type in _SCOPES:
        return _SCOPES[node_type], name
    if node_type in _IMPORTS:
        return "import", ""
    if node_type in ("preproc_def", "preproc_function_def"):
        return "macro", name
    if node_type in ("ui_signal", "ui_binding", "ui_property"):
        return node_type.removeprefix("ui_"), name
    is_function = node_type in _FUNCTIONS or _has_declarator(node, "function_declarator")
    if is_function:
        return qt_section or ("method" if scope_kind in ("class", "object") else "function"), name
    if node_type in _DECLARATIONS or node_type == "expression_statement":
        text = _slice(source, node)
        if node_type == "expression_statement" and node.named_children:
            assignment = node.named_children[0]
            left = assignment.child_by_field_name("left")
            if assignment.type == "assignment" and left is not None and left.type == "identifier":
                name = _slice(source, left)
        if re.search(r"\b(?:const|constexpr|val)\b", text.split("=", 1)[0]) or (name and name.isupper()):
            return "constant", name
        return ("variable" if name else "expression"), name
    return ("comment" if "comment" in node_type else node_type), name


def _body(node: Node) -> Node | None:
    """Получить тело контейнера из поля грамматики или известной формы Kotlin/QML."""
    return (node.child_by_field_name("body") or node.child_by_field_name("initializer")
            or next((child for child in node.named_children if child.type in ("class_body", "object_body")), None))


def _tree_symbols(source: bytes, children, scope=(), scope_kind="", qt_section="") -> Iterator[_Symbol]:
    """Обойти объявления и выделить локальные повреждённые участки дерева.

    Контейнеры сохраняют сведения о своем контексте и передают дочерним
    объявлениям имя области. При ошибке самостоятельная корректная
    декларация внутри общего узла всё равно может быть обработана.
    """
    for node in children:
        if node.is_missing:
            continue
        if node.type == "access_specifier":
            line = source[node.start_byte:source.find(b"\n", node.start_byte)] if b"\n" in source[node.start_byte:] else source[node.start_byte:]
            qt_section = "signal" if re.search(rb"\b(signals|Q_SIGNALS)\s*:", line) else (
                "slot" if re.search(rb"\b(slots|Q_SLOTS)\s*:", line) else ""
            )
            continue
        if node.type in _CONTAINERS and not node.has_error:
            declaration = node.child_by_field_name("declaration") or node.child_by_field_name("definition")
            if declaration is None and node.named_children:
                declaration = node.named_children[-1]
            if declaration is not None:
                kind, name = _classify(source, declaration, scope_kind, qt_section)
                yield _Symbol(node.start_byte, node.end_byte, node.type, kind, name, scope,
                              (_body(declaration) or declaration).start_byte if _body(declaration) else declaration.end_byte)
                body = _body(declaration)
                if body is not None and kind in ("class", "namespace", "object"):
                    yield from _tree_symbols(source, body.named_children, (*scope, name), kind)
            continue
        kind, name = _classify(source, node, scope_kind, qt_section)
        body = _body(node)
        if kind in ("class", "namespace", "object") and body is not None:
            # Сохраняем объявление контейнера целиком. Вложенные символы
            # получают свои координаты и контекст для поиска по методам.
            yield _Symbol(node.start_byte, node.end_byte, node.type, kind, name, scope, body.start_byte)
            yield from _tree_symbols(source, body.named_children, (*scope, name) if name else scope, kind)
        elif node.has_error:
            yield _Symbol(node.start_byte, node.end_byte, node.type, "text", "", scope, node.start_byte, True)
        else:
            header = body.start_byte if body is not None else node.end_byte
            yield _Symbol(node.start_byte, node.end_byte, node.type, kind, name, scope, header)


def _ui_symbols(source: bytes) -> list[_Symbol]:
    """Разобрать Qt Designer с точными смещениями и запретом DTD и внешних сущностей."""
    parser = expat.ParserCreate("UTF-8")
    stack = []
    symbols = []

    def forbid(*_ignored):
        """Прервать XML до обработки объявления сущностей или DTD."""
        raise ValueError("qt_ui_dtd")

    def start(kind: str, attrs: dict) -> None:
        """Сохранить начало элемента и исходные имена вложенных виджетов."""
        stack.append((kind, attrs.get("name", ""), parser.CurrentByteIndex))

    def end(kind: str) -> None:
        """Закрыть выбранную конструкцию по границам исходного XML."""
        _, name, left = stack.pop()
        if kind not in ("widget", "layout", "connection", "action", "property"):
            return
        right = parser.CurrentByteIndex
        if source[right:right + 2] == b"</":
            right = source.index(b">", right) + 1
        scope = tuple(item[1] for item in stack if item[0] in ("widget", "layout") and item[1])
        signature_end = min(right, source.index(b">", left) + 1)
        symbols.append(_Symbol(left, right, kind, kind, name, scope, signature_end))

    parser.StartDoctypeDeclHandler = forbid
    parser.ExternalEntityRefHandler = forbid
    parser.StartElementHandler = start
    parser.EndElementHandler = end
    try:
        parser.Parse(source, True)
    except (ValueError, expat.ExpatError):
        return [_Symbol(0, len(source), "xml_error", "text", "", (), 0, True)]
    return sorted(symbols, key=lambda item: item.start)


def _chunks(source: bytes, start: int, end: int, max_bytes: int) -> Iterator[tuple[int, int]]:
    """Разбить крупное объявление по целым строкам и границам кодовых точек."""
    while start < end:
        stop = min(end, start + max_bytes)
        if stop < end:
            newline = source.rfind(b"\n", start, stop)
            if newline >= start:
                stop = newline + 1
            else:
                while source[stop] & 0xC0 == 0x80:
                    stop -= 1
        yield start, stop
        start = stop


def _material_parts(
    source: bytes, symbol: _Symbol, language: str, version: UUID, line_starts: list[int], max_bytes: int,
) -> Iterator[Material]:
    """Подготовить читаемые части с одним ID и исходными строками и смещениями."""
    id_payload = json.dumps([language, symbol.node_type, symbol.start, symbol.end],
                            ensure_ascii=False, separators=(",", ":"))
    symbol_id = None if symbol.fallback else str(uuid5(version, id_payload))
    line_start = line_starts[bisect_right(line_starts, symbol.start) - 1]
    start = line_start if not source[line_start:symbol.start].strip() else symbol.start
    # Сигнатура берётся из начала узла один раз для всех его частей.
    # Размер ограничен, чтобы сложное объявление не дублировало весь файл.
    header = source[symbol.start:symbol.header_end].decode("utf-8").strip().splitlines()
    code = {"language": language, "symbol_kind": symbol.kind, "text_fallback": symbol.fallback}
    if symbol.name:
        code["symbol_name"] = symbol.name
    if symbol.scope:
        code["scope"] = "::".join(symbol.scope)
    if header and not symbol.fallback:
        code["signature"] = header[0][:1000]
    for left, right in _chunks(source, start, symbol.end, max_bytes):
        text = source[left:right].decode("utf-8")
        if not text.strip():
            continue
        location = {"start_line": bisect_right(line_starts, left), "end_line": bisect_right(line_starts, right - 1),
                    "start_byte": left, "end_byte": right}
        yield Material("code", location, text, (Representation.text(text),), code=code, symbol_id=symbol_id,
                       issues=("syntax_fallback",) if symbol.fallback else ())


def extract_code(
    file: str, data: bytes, version_id: str, *, header_map: tuple[tuple[str, str], ...] = (), max_bytes: int = 8000,
) -> list[Material]:
    """Разобрать исходник закреплённой грамматикой и передать фрагменты индексации.

    Смещения относятся к UTF-8 после удаления необязательной BOM.
    При недопустимых байтах декодирование завершается явной ошибкой.
    """
    if max_bytes < 4:
        raise ValueError("Для текста нужен предел хотя бы в четыре байта")
    language = language_for(file, header_map)
    if language is None:
        raise ValueError("Неизвестный формат исходника")
    source = data.removeprefix(b"\xef\xbb\xbf")
    source.decode("utf-8")
    if language == "qt-ui":
        symbols = _ui_symbols(source)
    else:
        module = "qmljs" if language == "qml" else language
        grammar = Language(import_module(f"tree_sitter_{module}").language())
        tree = Parser(grammar).parse(_parse_buffer(source, language))
        symbols = _tree_symbols(source, tree.root_node.named_children)
    line_starts = [0, *(match.end() for match in re.finditer(rb"\n", source))]
    version = UUID(version_id)
    return [item for symbol in symbols for item in _material_parts(source, symbol, language, version, line_starts,
                                                                    max_bytes)]
