"""Локальный разбор научного PDF с единым растром и локаторами страниц."""

from collections import defaultdict
from collections.abc import Callable
from contextlib import closing
import csv
from io import BytesIO, StringIO
from itertools import groupby
from math import isfinite
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from PIL import Image
import pypdfium2 as pdfium

from ..config import ExtractConfig
from .material import Material, Representation
from .pdf_inline import OcrWord, RasterBox, confirms_inline_math, formula_notation, inline_candidates
from .pdf_table_grid import ruled_table_cells


class PdfError(RuntimeError):
    """Фиксированный сбой разбора PDF, локального OCR или детекции."""


def _check_time(deadline: float) -> float:
    """Отдать оставшееся время парсинга либо закончить операцию."""
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise PdfError("pdf_timeout")
    return remaining


def _png(image: Image.Image) -> bytes:
    """Упаковать растр в читаемый PNG без сохранения координат в локаторе."""
    with BytesIO() as binary:
        image.save(binary, format="PNG")
        return binary.getvalue()


def _clip_box(coordinates, size: tuple[int, int]) -> RasterBox | None:
    """Ограничить рамку видимой областью после приведения координат."""
    if len(coordinates) != 4 or not all(isfinite(value) for value in coordinates):
        return None
    l, t, r, b = coordinates
    left, right = sorted((round(l), round(r)))
    top, bottom = sorted((round(t), round(b)))
    left, top = max(0, left), max(0, top)
    right, bottom = min(size[0], right), min(size[1], bottom)
    return (left, top, right, bottom) if left < right and top < bottom else None


def _layout_box(item, page_size, raster_size: tuple[int, int], page_no: int) -> RasterBox | None:
    """Перевести объявленное начало отсчёта Docling в пиксели видимого растра."""
    record = next((value for value in item.prov if value.page_no == page_no), None)
    if record is None or page_size.width <= 0 or page_size.height <= 0:
        return None
    horizontal = raster_size[0] / page_size.width
    vertical = raster_size[1] / page_size.height
    # Сильно различающийся масштаб обычно означает другую ориентацию или
    # другую видимую область. На такой геометрии не строим вырезку.
    if abs(horizontal / vertical - 1) > 0.025:
        return None
    box = record.bbox.to_top_left_origin(page_size.height)
    return _clip_box((box.l * horizontal, box.t * vertical, box.r * horizontal, box.b * vertical), raster_size)


def _overlap(first: RasterBox, second: RasterBox) -> float:
    """Измерить долю меньшей рамки, покрываемую пересечением."""
    width = max(0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0, min(first[3], second[3]) - max(first[1], second[1]))
    areas = [(box[2] - box[0]) * (box[3] - box[1]) for box in (first, second)]
    return width * height / min(areas)


def _ocr(path: Path, models: ExtractConfig, deadline: float, *, mode: int = 11, tsv: bool = False) -> str:
    """Запустить локальный Tesseract с ограниченным временем и заданными traineddata."""
    command = [
        "/usr/bin/tesseract", str(path), "stdout", "--tessdata-dir", str(models.tessdata_dir),
        "-l", "eng+rus", "--psm", str(mode),
    ]
    if tsv:
        command.append("tsv")
    try:
        return subprocess.check_output(command, timeout=_check_time(deadline), text=True, stderr=subprocess.DEVNULL)
    except (OSError, UnicodeError, subprocess.SubprocessError):
        raise PdfError("pdf_ocr") from None


def _ocr_words(path: Path, models: ExtractConfig, deadline: float) -> list[list[OcrWord]]:
    """Сгруппировать рамки слов Tesseract по строкам одного блока."""
    lines = {}
    output = _ocr(path, models, deadline, tsv=True)
    for word in csv.DictReader(StringIO(output), delimiter="\t"):
        if word["level"] != "5" or not word["text"].strip():
            continue
        key = tuple(word[name] for name in ("block_num", "par_num", "line_num"))
        left, top, width, height = (int(word[name]) for name in ("left", "top", "width", "height"))
        lines.setdefault(key, []).append(OcrWord(left, top, left + width, top + height, word["text"]))
    return list(lines.values())


def _native_words(textpage, position, size: tuple[int, int]) -> list[list[OcrWord]]:
    """Получить рамки слов из цифрового слоя и перевести через координаты PDFium."""
    records = textpage.get_text_range()
    lines = []
    cursor = 0
    for line in records.splitlines(keepends=True):
        words = []
        for match in re.finditer(r"\S+", line):
            points = []
            for index in range(cursor + match.start(), cursor + match.end()):
                try:
                    left, bottom, right, top = textpage.get_charbox(index)
                except (IndexError, pdfium.PdfiumError):
                    continue
                points.extend((position.to_bitmap(left, bottom), position.to_bitmap(right, top)))
            if not points:
                continue
            box = _clip_box((min(a for a, _ in points), min(b for _, b in points),
                             max(a for a, _ in points), max(b for _, b in points)), size)
            if box is not None:
                words.append(OcrWord(*box, match[0]))
        if words:
            lines.append(words)
        cursor += len(line)
    return lines


class FormulaModels:
    """Локальные модели разметки и распознавания формул для PDF и Word."""

    def __init__(self, models: ExtractConfig, *, transcribe: Callable[[bytes, float], str | None] | None = None):
        """Подготовить пути весов и отложить загрузку моделей до первого использования."""
        self.models = models
        self.layout = None
        self.recognizer = None
        self.transcribe = transcribe

    def _load(self, *, layout: bool = False) -> None:
        """Загрузить только локальную модель CPU для требуемой стадии."""
        os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
        from paddleocr import FormulaRecognition, LayoutDetection

        settings = {"device": "cpu", "cpu_threads": 2, "enable_mkldnn": False}
        if layout and self.layout is None:
            self.layout = LayoutDetection(model_name="PP-DocLayoutV2", model_dir=str(self.models.layout_model_dir),
                                          **settings)
        if not layout and self.recognizer is None:
            self.recognizer = FormulaRecognition(model_name="PP-FormulaNet_plus-S",
                                                 model_dir=str(self.models.formula_model_dir), **settings)

    def recognize(self, image: Image.Image, deadline: float) -> str | None:
        """Распознать отдельную область и вернуть её математическую запись при наличии."""
        _check_time(deadline)
        self._load()
        raster = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        (result,) = self.recognizer.predict(raster, batch_size=1)
        _check_time(deadline)
        answer = result.json["res"]["rec_formula"]
        return answer.strip() if isinstance(answer, str) and answer.strip() else None

    def recognize_bytes(self, data: bytes, deadline: float) -> str | None:
        """Распознать PNG или другое читаемое сохранённое изображение Word."""
        try:
            with Image.open(BytesIO(data)) as image:
                if image.width * image.height > 25_000_000:
                    return None
                return formula_notation(self.recognize(image, deadline))
        except (OSError, ValueError, Image.DecompressionBombError):
            return None

    def recognize_region(self, crop: Image.Image, deadline: float) -> str | None:
        """Повторить чтение подтверждённой области при нарушенной структуре LaTeX.

        Резервная модель получает только вырезку формулы и остаток
        общего дедлайна. От её ответа требуются математические признаки
        и замкнутые группы. При отказе вызывающий сохраняет сам растр.
        """
        notation = formula_notation(self.recognize(crop, deadline))
        if notation is not None or self.transcribe is None:
            return notation
        _check_time(deadline)
        candidate = formula_notation(self.transcribe(_png(crop), deadline))
        return candidate if candidate and confirms_inline_math(candidate) else None

    def regions(self, image: Image.Image, deadline: float) -> list[tuple[str, RasterBox]]:
        """Выделить формульные рамки на текущем растре до OCR-проверки слов."""
        _check_time(deadline)
        self._load(layout=True)
        bgr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        (result,) = self.layout.predict(bgr, batch_size=1)
        _check_time(deadline)
        boxes = []
        for entry in result.json["res"]["boxes"]:
            label = entry["label"]
            if label not in ("inline_formula", "display_formula"):
                continue
            box = _clip_box(entry["coordinate"], image.size)
            if box is not None:
                boxes.append((label.removesuffix("_formula"), box))
        return boxes


def _convert_layout(path: Path, scan_flags: list[bool], models: ExtractConfig, deadline: float) -> dict:
    """Провести Docling отдельно на диапазонах с нативным текстом и OCR."""
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import OcrMode, PdfPipelineOptions, TableFormerMode, TableStructureOptions, TesseractCliOcrOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.exceptions import ConversionError

    pages = {}
    converters = {}
    runs = groupby(enumerate(scan_flags, start=1), key=lambda item: item[1])
    for scanned, group in runs:
        _check_time(deadline)
        numbers = [number for number, _ in group]
        if scanned not in converters:
            options = PdfPipelineOptions(
                artifacts_path=models.docling_model_dir,
                accelerator_options=AcceleratorOptions(num_threads=2, device=AcceleratorDevice.CPU),
                do_ocr=scanned, do_table_structure=True,
                ocr_options=TesseractCliOcrOptions(
                    lang=["rus", "eng"], mode=OcrMode.FULL_PAGE,
                    tesseract_cmd="/usr/bin/tesseract", path=str(models.tessdata_dir), psm=11,
                ),
                table_structure_options=TableStructureOptions(mode=TableFormerMode.ACCURATE, do_cell_matching=True),
            )
            converters[scanned] = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
        try:
            converted = converters[scanned].convert(path, page_range=(numbers[0], numbers[-1])).document
        except ConversionError:
            continue
        by_page = defaultdict(list)
        for item, _ in converted.iterate_items():
            for page_no in {proof.page_no for proof in getattr(item, "prov", ())}:
                by_page[page_no].append(item)
        for page_no in numbers:
            if page_no in converted.pages:
                pages[page_no] = converted.pages[page_no].size, by_page[page_no]
    return pages


def _cell(row: int, last_row: int, column: int, last_column: int, text: str, header: bool) -> dict:
    """Привести индексы разборщика к включительным номерам с единицы."""
    return {"row_start": row, "row_end": last_row, "column_start": column, "column_end": last_column,
            "text": text, "header": header}


def _table(
    item, box: RasterBox | None, page_image: Image.Image, page_no: int, scanned: bool, solo: bool,
    scratch: Path, models: ExtractConfig, deadline: float,
) -> Material:
    """Сохранить структуру Docling и уточнить уверенную сетку OCR вырезок ячеек."""
    cells = [
        _cell(cell.start_row_offset_idx + 1, cell.end_row_offset_idx,
              cell.start_col_offset_idx + 1, cell.end_col_offset_idx, cell.text, bool(cell.column_header))
        for cell in item.data.table_cells
    ]
    preview = page_image.crop(box) if box is not None else None
    header_texts = {cell["text"].strip().casefold() for cell in cells if cell["header"]}
    covers_page = box is not None and (box[2] - box[0]) > page_image.width * 0.7
    if scanned and box is not None:
        regions = ([page_image] if solo and covers_page else []) + [page_image.crop(box)]
        for region in regions:
            grid = ruled_table_cells(region)
            if not grid:
                continue
            extracted = []
            for cell in grid:
                left, top, right, bottom = cell.box
                pad = min(right - left, bottom - top) // 16
                region.crop((left + pad, top + pad, right - pad, bottom - pad)).save(scratch)
                text = _ocr(scratch, models, deadline, mode=6).strip()
                extracted.append(_cell(cell.row + 1, cell.row + 1, cell.start_column + 1, cell.end_column,
                                       text, cell.row == 0 or text.casefold() in header_texts))
            if any(cell["text"] for cell in extracted):
                cells = extracted
                bounds = (min(cell.box[0] for cell in grid), min(cell.box[1] for cell in grid),
                          max(cell.box[2] for cell in grid) + 1, max(cell.box[3] for cell in grid) + 1)
                preview = region.crop(bounds)
                break
    facts = {"cells": cells, "row_count": max((item["row_end"] for item in cells), default=0),
             "column_count": max((item["column_end"] for item in cells), default=0)}
    reps = (Representation.structured(facts),)
    if preview is not None:
        reps += (Representation("preview", "image/png", _png(preview)),)
    issues = () if cells and any(cell["text"] for cell in cells) else ("pdf_table_incomplete",)
    return Material("table", {"page": page_no}, "\n".join(cell["text"] for cell in cells), reps, facts, issues)


def _raster_objects(page, position, size: tuple[int, int], scanned: bool) -> list[tuple[RasterBox, Representation]]:
    """Извлечь доступные исходные пиксели растровых рисунков PDF."""
    objects = []
    for image in page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE]):
        try:
            l, b, r, t = image.get_bounds()
            corners = [position.to_bitmap(x, y) for x, y in ((l, b), (l, t), (r, b), (r, t))]
            box = _clip_box((min(x for x, _ in corners), min(y for _, y in corners),
                             max(x for x, _ in corners), max(y for _, y in corners)), size)
            if box is None or (scanned and (box[2] - box[0]) * (box[3] - box[1]) > size[0] * size[1] * 0.80):
                continue
            with BytesIO() as output:
                image.extract(output, fb_format="png")
                payload = output.getvalue()
            with Image.open(BytesIO(payload)) as opened:
                mime = Image.MIME.get(opened.format, "application/octet-stream")
        except (OSError, RuntimeError, ValueError, pdfium.PdfiumError):
            continue
        objects.append((box, Representation("original", mime, payload)))
    return objects


def _formula_material(placement: str, image: Image.Image, latex: str | None, page: int) -> Material:
    """Сохранить визуальную копию в любом случае и структуру LaTeX при наличии."""
    facts = {"placement": placement, "latex": latex}
    reps = (Representation("preview", "image/png", _png(image)),)
    if latex:
        reps += (Representation.structured(facts),)
    return Material("formula", {"page": page}, latex, reps, facts, ("pdf_formula_unreadable",) if latex is None else ())


def _page_materials(
    page, page_no: int, scanned: bool, layout_record, models: ExtractConfig, formulas: FormulaModels,
    scratch: Path, deadline: float,
) -> list[Material]:
    """Согласовать элементы одной страницы, сохраняя из геометрии только её номер."""
    _check_time(deadline)
    size = page.get_size()
    scale = min(2.0, 4096.0 / max(size))
    materials = []
    with closing(page.render(scale=scale)) as raster, closing(page.get_textpage()) as textpage:
        image = raster.to_pil().convert("RGB")
        position = raster.get_posconv(page)
        picture_objects = _raster_objects(page, position, image.size, scanned)
        page_size, layout_items = layout_record if layout_record else (None, [])
        table_count = sum(item.label == "table" for item in layout_items)
        layout_formulas = []
        for item in layout_items:
            _check_time(deadline)
            location = {"page": page_no}
            if item.label in ("table", "picture", "formula", "chart"):
                box = _layout_box(item, page_size, image.size, page_no)
                if item.label == "table":
                    materials.append(_table(item, box, image, page_no, scanned, table_count == 1,
                                            scratch, models, deadline))
                elif item.label == "formula":
                    if box is not None:
                        layout_formulas.append(box)
                elif box is not None:
                    preview = Representation("preview", "image/png", _png(image.crop(box)))
                    matches = [i for i, (bounds, _) in enumerate(picture_objects) if _overlap(bounds, box) >= 0.7]
                    originals = [picture_objects[i][1] for i in matches]
                    picture_objects = [entry for i, entry in enumerate(picture_objects) if i not in matches]
                    materials.append(Material("image", location, representations=(*originals, preview)))
                continue
            text = str(getattr(item, "text", "")).strip()
            if text:
                materials.append(Material("text", location, text, (Representation.text(text),)))
        if not any(item.kind == "text" for item in materials):
            if scanned:
                image.save(scratch)
                fallback = _ocr(scratch, models, deadline).strip()
            else:
                fallback = textpage.get_text_bounded().strip()
            if fallback:
                issues = ("pdf_layout_partial",) if not layout_record else ()
                materials.append(Material("text", {"page": page_no}, fallback, (Representation.text(fallback),),
                                          issues=issues))
        for _, original in picture_objects:
            materials.append(Material("image", {"page": page_no}, representations=(original,)))

        marked = []
        model_boxes = formulas.regions(image, deadline)
        for placement, box in model_boxes:
            crop = image.crop(box)
            latex = formulas.recognize_region(crop, deadline)
            materials.append(_formula_material(placement, crop, latex, page_no))
            marked.append(box)
        if scanned:
            image.save(scratch)
            words = _ocr_words(scratch, models, deadline)
        else:
            words = _native_words(textpage, position, image.size)
        for line in words:
            for box in inline_candidates(line, image.size):
                if any(_overlap(box, seen) >= 0.6 for seen in marked):
                    continue
                crop = image.crop(box)
                latex = formula_notation(formulas.recognize(crop, deadline))
                if latex and confirms_inline_math(latex):
                    materials.append(_formula_material("inline", crop, latex, page_no))
                    marked.append(box)
        for box in layout_formulas:
            if not any(_overlap(box, seen) >= 0.6 for seen in marked):
                crop = image.crop(box)
                materials.append(_formula_material("display", crop, formulas.recognize_region(crop, deadline), page_no))
    return materials


def extract_pdf(
    data: bytes, models: ExtractConfig, *, max_pages: int, deadline: float,
    transcribe: Callable[[bytes, float], str | None] | None = None,
) -> list[Material]:
    """Извлечь PDF исходными номерами страниц и локальными моделями без внешних сервисов."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    formulas = FormulaModels(models, transcribe=transcribe)
    result = []
    try:
        with TemporaryDirectory() as temporary, pdfium.PdfDocument(data) as document:
            if not 1 <= len(document) <= max_pages:
                raise PdfError("pdf_page_budget")
            directory = Path(temporary)
            path = directory / "snapshot.pdf"
            path.write_bytes(data)
            flags = []
            for page in document:
                _check_time(deadline)
                with closing(page), closing(page.get_textpage()) as text:
                    content = text.get_text_bounded()
                    flags.append(not any(character.isalnum() for character in content))
            layout = _convert_layout(path, flags, models, deadline)
            scratch = directory / "ocr.png"
            for number, scanned in enumerate(flags, start=1):
                with closing(document[number - 1]) as page:
                    result.extend(_page_materials(page, number, scanned, layout.get(number), models, formulas,
                                                  scratch, deadline))
    except (OSError, pdfium.PdfiumError):
        raise PdfError("pdf_read") from None
    _check_time(deadline)
    return result
