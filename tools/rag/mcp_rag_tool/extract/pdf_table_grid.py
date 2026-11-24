"""Уточнение структуры сканированной таблицы по видимым линиям сетки."""

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class RuledCell:
    """Ячейка с индексами с нуля, исключающим концом столбца и рамкой вырезки."""

    row: int
    start_column: int
    end_column: int
    box: tuple[int, int, int, int]


def _line_centers(marked: np.ndarray) -> list[int]:
    """Представить соседние пиксели одной толстой линии её центральным пикселем."""
    indices = np.flatnonzero(marked)
    groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    return [int(group[len(group) // 2]) for group in groups if group.size]


def _vertical_support(band: np.ndarray) -> np.ndarray:
    """Измерить самую длинную непрерывную черту в каждом столбце между строками.

    Короткие глифы внутри объединённой ячейки могут пересечь позицию
    отсутствующего разделителя. Используем непрерывный отрезок, чтобы
    отдельные штрихи букв не складывались в границу ячейки.
    """
    positions = np.arange(1, len(band) + 1)[:, None]
    latest_white = np.maximum.accumulate(np.where(band, 0, positions), axis=0)
    return (positions - latest_white).max(axis=0) / len(band)


def ruled_table_cells(image: Image.Image) -> list[RuledCell]:
    """Восстановить замкнутую прямоугольную сетку и горизонтальные объединения.

    Вход представляет одну кандидатную область таблицы. Горизонтальные
    линии должны почти непрерывно покрывать её ширину. Внутри каждой пары
    горизонтальных линий обязательны видимые внешние границы. Промежуточная
    вертикальная линия должна либо покрывать почти всю высоту строки,
    либо уверенно отсутствовать. Для двусмысленной сетки возвращается
    пустой список, чтобы вызывающий код мог сохранить результат модели.
    """
    height, width = image.height, image.width
    if height < 32 or width < 32:
        return []

    ink = np.asarray(image.convert("L")) < 225
    horizontal = _line_centers(np.count_nonzero(ink, axis=1) > width * 0.5)
    if len(horizontal) < 3 or min(np.diff(horizontal)) < max(6, height * 0.08):
        return []

    bands = list(zip(horizontal, horizontal[1:]))
    strengths = []
    for top, bottom in bands:
        padding = max(2, (bottom - top) // 15)
        strengths.append(_vertical_support(ink[top + padding:bottom - padding]))
    strengths = np.stack(strengths)
    vertical = _line_centers(np.any(strengths >= 0.95, axis=0))
    if len(vertical) < 3 or min(np.diff(vertical)) < width * 0.06:
        return []

    # Полные горизонтали исключают сетку с неоднозначным вертикальным
    # объединением. Геометрию такой таблицы оставляем модели.
    line_coverage = ink[np.array(horizontal), vertical[0]:vertical[-1]].mean(axis=1)
    if np.any(line_coverage < 0.95):
        return []
    separators = strengths[:, vertical]
    if np.any(separators[:, [0, -1]] < 0.95) or np.any((separators > 0.45) & (separators < 0.95)):
        return []

    cells = []
    for row, ((top, bottom), scores) in enumerate(zip(bands, separators)):
        boundaries = np.flatnonzero(scores >= 0.95).tolist()
        for start, end in zip(boundaries, boundaries[1:]):
            cells.append(RuledCell(row, start, end, (vertical[start], top, vertical[end], bottom)))
    return cells
