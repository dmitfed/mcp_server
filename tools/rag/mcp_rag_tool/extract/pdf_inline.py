"""Выделение кандидатов во внутристрочные формулы по словам видимого растра."""

from collections.abc import Sequence
from itertools import groupby
import re
from statistics import median
from typing import NamedTuple

RasterBox = tuple[int, int, int, int]
_OPERATORS = frozenset("=+−±≠≤≥≈×÷√∑∫∏")
_PROSE = re.compile(r"[^\W\d_]{2,}[,.!?;:]?")
_INDEX = re.compile(r"[^\W\d_]\d+")
_MATH_LATEX = re.compile(r"\\(?:sqrt|frac|sum|int|prod|log|sin|cos|lim)(?![a-z])|[\^_]\{")
_SIMPLE_FORMULA = re.compile(r"(?:[^\W\d_]|\d+)(?:[=+−±≠≤≥≈×÷-](?:[^\W\d_]|\d+))+")
_LATEX_DELIMITERS = re.compile(r"\\(?:[A-Za-z]+|[^\n])|[{}]")


class OcrWord(NamedTuple):
    """Ограничивающая рамка слова от OCR и текст этого слова."""

    left: int
    top: int
    right: int
    bottom: int
    text: str


def inline_candidates(words: Sequence[OcrWord], image_size: tuple[int, int]) -> list[RasterBox]:
    """Получить вырезки для распознавания формул, окружённых прозой в одной OCR-строке.

    Слова сортируются слева направо. Кандидат должен содержать видимый
    оператор и соседние признаки формулы, например индекс, простую
    переменную или глиф выше обычной строки. Разрыв между токенами и
    слова прозы ограничивают один кандидат. Поля вырезки привязаны к
    высоте печати и ограничены рамками соседних слов и страницы.
    """
    words = sorted(words, key=lambda word: word.left)
    if len(words) < 4:
        return []
    height = median(word.bottom - word.top for word in words)
    if height <= 0:
        return []

    operator_flags = [bool(_OPERATORS.intersection(word.text)) for word in words]
    math_flags = [
        has_operator or word.bottom - word.top > height * 1.4
        or bool(_INDEX.fullmatch(word.text)) or (len(word.text) == 1 and word.text.isalnum())
        for word, has_operator in zip(words, operator_flags)
    ]
    # Высокие буквы и номера встречаются также в прозе. Одиночный знак
    # или группа без оператора сами по себе не дают формульной вырезки.
    candidates = []
    for is_math, group in groupby(range(len(words)), key=math_flags.__getitem__):
        indices = list(group)
        start, end = indices[0], indices[-1]
        if not is_math or start == 0 or end + 1 == len(words) or start == end:
            continue
        if not any(operator_flags[start:end + 1]):
            continue
        before, after = words[start - 1], words[end + 1]
        if not (_PROSE.fullmatch(before.text) and _PROSE.fullmatch(after.text)):
            continue
        segment = words[start:end + 1]
        if any(right.left - left.right > height * 2 for left, right in zip(segment, segment[1:])):
            continue
        horizontal_pad = max(3, round(height * 0.36))
        top_pad = max(4, round(height * 0.58))
        bottom_pad = max(3, round(height * 0.30))
        box = (
            max(0, before.right, segment[0].left - horizontal_pad),
            max(0, min(word.top for word in segment) - top_pad),
            min(image_size[0], after.left, segment[-1].right + horizontal_pad),
            min(image_size[1], max(word.bottom for word in segment) + bottom_pad),
        )
        # Наложение слов OCR иногда оставляет вырезку нулевой ширины.
        if box[0] < box[2] and box[1] < box[3]:
            candidates.append(box)
    return candidates


def confirms_inline_math(latex: str) -> bool:
    """Подтвердить вырезку по структуре LaTeX, полученной от распознавателя.

    Принимаются математические команды, индексы и простые выражения с
    операндами. Группы из нескольких букв внутри текстовых команд
    отсеиваются: распознаватель способен преобразовать обычную строку
    прозы в синтаксически допустимый LaTeX.
    """
    if re.search(r"\\(?:text|mathrm)\{[^{}]*[^\W\d_]{2}[^{}]*\}", latex):
        return False
    return bool(_MATH_LATEX.search(latex) or _SIMPLE_FORMULA.fullmatch("".join(latex.split())))


def formula_notation(value: str | None) -> str | None:
    r"""Убрать внешнюю математическую обёртку и проверить вложенность LaTeX.

    Экранированные скобки относятся к самой формуле. Фигурные группы
    и пары `\left` и `\right` описывают структуру, поэтому незакрытые
    группы возвращаются вызывающему как неудача распознавания.
    Проверка структуры сама по себе не подтверждает точность символов.
    """
    if not value or not (notation := value.strip()) or notation.casefold() == "unreadable":
        return None
    for opening, closing in (("$$", "$$"), (r"\[", r"\]"), (r"\(", r"\)"), ("$", "$")):
        if notation.startswith(opening) and notation.endswith(closing):
            notation = notation[len(opening):-len(closing)].strip()
            break
    if not notation or "`" in notation:
        return None
    expected = []
    for token in _LATEX_DELIMITERS.findall(notation):
        if token == "{":
            expected.append("}")
        elif token == r"\left":
            expected.append(r"\right")
        elif token in ("}", r"\right") and (not expected or expected.pop() != token):
            return None
    return None if expected else notation
