"""Ранние пробы границ песочницы Word и геометрии контрольного PDF."""

from base64 import b64decode, b64encode
from contextlib import closing
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile
import zlib

from mcp_rag_tool.extract import office_runtime
from mcp_rag_tool.extract.pdf_inline import OcrWord, confirms_inline_math, inline_candidates
from test_qdrant_store import QdrantFixture


_FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "documents.json").read_text())


def _pdf_stream(content: bytes, attributes: bytes = b"") -> bytes:
    """Записать PDF-поток с длиной исходных байтов и точными атрибутами."""
    return b"<< /Length %d " % len(content) + attributes + b" >>\nstream\n" + content + b"\nendstream"


def _assemble_pdf(objects: tuple[bytes, ...]) -> bytes:
    """Собрать контрольный PDF с точными смещениями объектов и таблицей xref."""
    result = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for index, obj in enumerate(objects, 1):
        offsets.append(len(result))
        result.extend(b"%d 0 obj\n" % index + obj + b"\nendobj\n")
    xref = len(result)
    result.extend(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    for offset in offsets:
        result.extend(b"%010d 00000 n \n" % offset)
    result.extend(b"trailer\n<< /Root 1 0 R /Size %d >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref))
    return bytes(result)


def _table_bitmap():
    """Нарисовать проверяемую таблицу скана с объединённым заголовком."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("L", (900, 480), color=255)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("DejaVuSans.ttf", 48)
    grid = 192
    draw.rectangle((25, 25, 875, 455), outline=grid, width=3)
    for y in (153, 285):
        draw.line((25, y, 875, y), fill=grid, width=3)
    for x in (310, 600):
        draw.line((x, 153, x, 455), fill=grid, width=3)
    for text, xy in (
        ("Rectangle sample", (190, 61)),
        ("Width", (65, 188)), ("Высота", (350, 188)), ("Area", (660, 188)),
        ("6", (65, 328)), ("7", (350, 328)), ("42", (660, 328)),
    ):
        draw.text(xy, text, font=font, fill=0)
    return image


def hybrid_pdf(*, with_figure: bool = False) -> bytes:
    """Собрать двухстраничный PDF с цифровой областью и чистым сканом.

    Первая страница намеренно имеет смещение CropBox и поворот. У второй
    страницы только изображение с таблицей. Скан нельзя прочитать из
    текстового слоя PDF. Смещения объектов вычисляются из готовых байтов.
    """
    data = _FIXTURES["hybrid_pdf"]
    coords = " ".join(map(str, data["crop_box"]))
    bitmap = _table_bitmap()
    content = (
        f"BT /F1 22 Tf 90 470 Td ({data['digital_text']}) Tj "
        f"30 -120 Td ({data['display_formula']}) Tj ET"
    ).encode("ascii")
    figure_ref = " /XObject << /Diagram 9 0 R >>" if with_figure else ""
    if with_figure:
        content += b" q 150 0 0 50 125 145 cm /Diagram Do Q"
    digital_page = (
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 420 600] /CropBox [{coords}] "
        f"/Rotate {data['rotation']} /Resources << /Font << /F1 5 0 R >>{figure_ref} >> /Contents 4 0 R >>"
    ).encode("ascii")
    image_attributes = (
        f"/Type /XObject /Subtype /Image /Width {bitmap.width} /Height {bitmap.height} "
        "/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode"
    ).encode("ascii")
    objects = (
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>",
        digital_page,
        _pdf_stream(content),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 450 240] "
        b"/Resources << /XObject << /Scan 7 0 R >> >> /Contents 8 0 R >>",
        _pdf_stream(zlib.compress(bitmap.tobytes()), image_attributes),
        _pdf_stream(b"q 450 0 0 240 0 0 cm /Scan Do Q"),
    )
    if with_figure:
        objects += (_scientific_raster(),)
    return _assemble_pdf(objects)


def _scientific_raster() -> bytes:
    """Встроить рисунок как RGB-пиксели без потерь для побайтовой сверки цвета."""
    from PIL import Image, ImageDraw

    with Image.new("RGB", (300, 100), "white") as bitmap:
        draw = ImageDraw.Draw(bitmap)
        draw.ellipse((24, 18, 88, 82), fill="#2452cc")
        draw.line((118, 50, 251, 50), fill="black", width=7)
        draw.polygon(((251, 30), (280, 50), (251, 70)), fill="black")
        raster = zlib.compress(bitmap.tobytes())
    return _pdf_stream(raster, b"/Type /XObject /Subtype /Image /Width 300 /Height 100 "
                       b"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode")


def scientific_pdf() -> bytes:
    """Сгенерировать цифровую страницу с векторной диаграммой и исходным растром."""
    specimen = _FIXTURES["scientific_pdf"]
    # Векторная диаграмма состоит из независимых контуров PDF. Растровый
    # рисунок ниже размещён XObject и сохраняет свои исходные пиксели.
    content = (
        f"BT /F1 23 Tf 50 714 Td ({specimen['title']}) Tj "
        "0 -43 Td /F1 12 Tf (Synthetic article with instrument results and two figures.) Tj ET "
        "q 1 1 1 rg 87 390 426 230 re f "
        "0.07 0.10 0.17 RG 2 w 115 410 m 115 600 l 490 410 m 115 410 l S "
        "0.145 0.321 0.8 rg 160 411 48 52 re f 0.16 0.63 0.38 rg 270 411 48 116 re f "
        "0.90 0.40 0.15 rg 380 411 48 168 re f Q "
        "BT /F1 12 Tf 128 377 Td (Figure 1. Three vertical bars record increasing pressure.) Tj ET "
        "q 300 0 0 100 150 202 cm /Diagram Do Q "
        "BT /F1 12 Tf 128 177 Td (Figure 2. Blue circle and a right-pointing arrow.) Tj ET "
        "BT /F1 12 Tf 50 102 Td (The plotted values are calibration observations.) Tj ET"
    ).encode("ascii")
    return _assemble_pdf((
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 760] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> /XObject << /Diagram 6 0 R >> >> >>",
        _pdf_stream(content),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        _scientific_raster(),
    ))


def _ocr_lines(image: Path, tessdata: Path) -> list[list[OcrWord]]:
    """Получить строки OCR и рамки их слов в пикселях контрольного растра.

    TSV сохраняет служебные уровни страницы, блока и абзаца. В группу
    строки входят только распознанные слова, которым Tesseract назначил
    одинаковый идентификатор строки внутри блока и абзаца.
    """
    tsv = subprocess.check_output([
        "/usr/bin/tesseract", str(image), "stdout", "--tessdata-dir", str(tessdata),
        "-l", "eng+rus", "--psm", "11", "tsv",
    ], text=True, timeout=45)
    lines = {}
    for word in csv.DictReader(StringIO(tsv), delimiter="\t"):
        if word["level"] != "5" or not word["text"].strip():
            continue
        key = tuple(word[name] for name in ("page_num", "block_num", "par_num", "line_num"))
        left, top, width, height = (int(word[name]) for name in ("left", "top", "width", "height"))
        lines.setdefault(key, []).append(OcrWord(left, top, left + width, top + height, word["text"]))
    return list(lines.values())


class OfficeSandboxTests(unittest.TestCase):
    """Проверить неизменные границы процесса Writer и чтения результата."""

    def test_conversion_refuses_isolation_error(self):
        """Подтвердить отказ без повторного запуска Writer вне песочницы."""
        with patch.object(office_runtime.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "bwrap")) as run:
            with self.assertRaisesRegex(office_runtime.OfficeRuntimeError, "office_isolation_or_conversion"):
                office_runtime.convert_word_snapshot(b"input", suffix=".doc", timeout=2, max_output_bytes=1000)
        run.assert_called_once()
        command = run.call_args.args[0]
        self.assertEqual(command[0], "/usr/bin/bwrap")
        self.assertIn("--unshare-net", command)
        self.assertIn("--unshare-pid", command)
        self.assertIn("--clearenv", command)

    def test_read_output_checks_type_and_size(self):
        """Проверить бюджет результата и отказ читать ссылку, созданную потомком."""
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            regular = directory / "output.docx"
            regular.write_bytes(b"abcd")
            self.assertEqual(office_runtime._read_output(regular, 4), b"abcd")
            with self.assertRaisesRegex(office_runtime.OfficeRuntimeError, "office_output_size"):
                office_runtime._read_output(regular, 3)
            link = directory / "link.docx"
            link.symlink_to(regular)
            with self.assertRaisesRegex(office_runtime.OfficeRuntimeError, "office_output_missing"):
                office_runtime._read_output(link, 4)

    @unittest.skipUnless(os.environ.get("MCP_RAG_PROBE_WRITER") == "1", "требуется изолированный Writer")
    def test_real_writer_probe(self):
        """Пропустить синтетический DOCX через общий рабочий запуск UNO."""
        self.assertEqual(office_runtime._PROBE_TEXT, _FIXTURES["word_runtime_probe"]["marker"])
        office_runtime.probe_office()

    @unittest.skipUnless(os.environ.get("MCP_RAG_PROBE_WRITER") == "1", "требуется изолированный Writer")
    def test_real_writer_mounts_and_network_namespace(self):
        """Проверить видимость только подготовленных файлов и отдельную сеть."""
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "snapshot.docx"
            source.write_bytes(office_runtime._probe_document())
            outside = root / "host-only.txt"
            outside.write_text("MCP RAG host-only fixture")
            output = root / "output"
            output.mkdir()
            command = office_runtime._sandbox_command(source, output)
            result = subprocess.check_output([
                *command[:command.index("--") + 1], "/usr/bin/python3", "-I", "-c",
                "import os, pathlib, sys\n"
                "assert pathlib.Path('/work/snapshot.docx').is_file()\n"
                "assert not pathlib.Path(sys.argv[1]).exists()\n"
                "print(os.readlink('/proc/self/ns/net'))\n",
                str(outside),
            ], text=True, timeout=10)
        self.assertNotEqual(result.strip(), os.readlink("/proc/self/ns/net"))

    @unittest.skipUnless(os.environ.get("MCP_RAG_PROBE_WRITER") == "1", "требуется изолированный Writer")
    def test_embedded_macro_does_not_write_marker(self):
        """Загрузить внутренний контрольный документ с макросом в песочнице."""
        specimen = _FIXTURES["word_policy_canary"]
        source = Path(__file__).parent / "fixtures" / specimen["file"]
        self.assertEqual(sha256(source.read_bytes()).hexdigest(), specimen["sha256"])
        with ZipFile(source) as archived_probe:
            self.assertIn(specimen["marker"].encode(), archived_probe.read("Basic/Standard/Module1.xml"))
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            command = office_runtime._sandbox_command(source, output)
            subprocess.run(command, check=True, timeout=20)
            self.assertFalse((output / specimen["marker"]).exists())
            with ZipFile(output / "converted.docx") as normalized:
                self.assertIn(specimen["text"].encode(), normalized.read("word/document.xml"))

    @unittest.skipUnless(os.environ.get("MCP_RAG_PROBE_WRITER") == "1", "требуется изолированный Writer")
    def test_external_section_uses_cached_content(self):
        """Дать Writer доступ к изменившемуся ресурсу и проверить сохранённый кеш."""
        specimen = _FIXTURES["word_link_canary"]
        fixtures = Path(__file__).parent / "fixtures"
        source = fixtures / specimen["file"]
        linked_file = (fixtures / specimen["linked_file"]).read_bytes()
        self.assertEqual(sha256(source.read_bytes()).hexdigest(), specimen["sha256"])
        self.assertEqual(sha256(linked_file).hexdigest(), specimen["linked_sha256"])
        with ZipFile(source) as linked_document:
            address = f'file:///work/output/{specimen["linked_file"]}'.encode()
            self.assertIn(address, linked_document.read("content.xml"))
        with ZipFile(BytesIO(linked_file)) as target:
            self.assertIn(specimen["link_marker"].encode(), target.read("content.xml"))
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            # Ресурс находится в разрешённом каталоге, поэтому проверяется
            # именно настройка обновления документа, а не отсутствие файла.
            (output / specimen["linked_file"]).write_bytes(linked_file)
            subprocess.run(office_runtime._sandbox_command(source, output), check=True, timeout=20)
            with ZipFile(output / "converted.docx") as normalized:
                content = normalized.read("word/document.xml")
        self.assertIn(specimen["cached_marker"].encode(), content)
        self.assertNotIn(specimen["link_marker"].encode(), content)


@unittest.skipUnless(os.environ.get("MCP_RAG_PROBE_RASTER_WORD"), "требуются Writer и локальный llama.cpp")
class RasterWordDependencyTests(unittest.TestCase):
    """Проверить различимость двух растровых вложений настоящего бинарного DOC."""

    def test_formula_image_and_ordinary_illustration_have_distinct_labels(self):
        """Нормализовать DOC в песочнице и передать каждое изображение описателю."""
        from acceptance import _artifact, _request, _server
        from time import monotonic
        from mcp_rag_tool.extract.word import extract_word

        fixtures = Path(__file__).parent / "fixtures"
        specimen = _FIXTURES["raster_word"]
        source = (fixtures / specimen["file"]).read_bytes()
        self.assertEqual(sha256(source).hexdigest(), specimen["sha256"])
        normalized = office_runtime.convert_word_snapshot(
            source, suffix=".doc", timeout=20, max_output_bytes=1024 * 1024,
        )
        with ZipFile(BytesIO(normalized)) as document:
            # Эталон намеренно содержит только рисунки без OLE и OMML.
            self.assertFalse(any(name.startswith("word/embeddings/") for name in document.namelist()))
            self.assertNotIn(b"<m:oMath", document.read("word/document.xml"))
            images = {name: document.read(name) for name in specimen["images"]}

        bundle = Path(os.environ["MCP_RAG_PROBE_RASTER_WORD"]).resolve(strict=True)
        manifest = json.loads((fixtures / "artifacts.lock.json").read_text(encoding="utf-8"))
        files = manifest["artifacts"]
        with _server(
            _artifact(bundle, files["llama_cpu"]), _artifact(bundle, files["describe"]),
            ["--ctx-size", "4096", "--jinja", "--reasoning", "off",
             "--mmproj", str(_artifact(bundle, files["projector"])), "--no-mmproj-offload"],
            threads=4,
        ) as endpoint:
            def classify(data: bytes, _: str) -> bool:
                """Проверить рабочую классификацию содержимого вложения через Qwen3-VL."""
                encoded = "data:image/png;base64," + b64encode(data).decode("ascii")
                prompt = (
                    "Does this image primarily show a mathematical equation written with symbols? "
                    "Answer with exactly one word. Use FORMULA for an equation, IMAGE otherwise."
                )
                response = _request(endpoint, "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": encoded}},
                    ]}],
                    "temperature": 0, "max_tokens": 12,
                })
                return response["choices"][0]["message"]["content"].strip().rstrip(".").upper() == "FORMULA"

            for name, data in images.items():
                with self.subTest(attachment=name):
                    self.assertEqual("FORMULA" if classify(data, "image/png") else "IMAGE", specimen["images"][name])
            parsed = extract_word(source, suffix=".doc", max_unpacked_bytes=1024 * 1024,
                                  deadline=monotonic() + 45, classify=classify)
            (formula,) = [item for item in parsed if item.kind == "formula"]
            self.assertIn("native_formula_absent", formula.issues)
            self.assertIn("object", formula.location)
            self.assertTrue(any(item.kind == "image" and item.representations for item in parsed))


@unittest.skipUnless(os.environ.get("MCP_RAG_PROBE_WORD_FIXTURES"), "требуется закреплённый образец DOC")
class LegacyWordDependencyTests(unittest.TestCase):
    """Сверить исходный OLE-поток и нормализованное представление формулы."""

    def test_legacy_equation_package_can_be_read(self):
        """Открыть неизменённый поток ObjectPool из исходного DOC до конвертации."""
        import olefile

        specimen = _FIXTURES["legacy_equation_package"]
        root = Path(os.environ["MCP_RAG_PROBE_WORD_FIXTURES"])
        content = (root / specimen["file"]).read_bytes()
        self.assertEqual(sha256(content).hexdigest(), specimen["sha256"])
        with olefile.OleFileIO(BytesIO(content)) as compound:
            with compound.openstream(specimen["stream"]) as stream:
                package = stream.read()
        self.assertEqual(sha256(package).hexdigest(), specimen["stream_sha256"])
        with ZipFile(BytesIO(package)) as formula:
            self.assertEqual(formula.read("mimetype"), b"application/vnd.oasis.opendocument.formula")

    def test_mathtype_native_stream_can_be_read(self):
        """Сверить исходный Equation Native из ZIP и вложенного контейнера OLE."""
        import olefile

        specimen = _FIXTURES["native_equation_object"]
        root = Path(os.environ["MCP_RAG_PROBE_WORD_FIXTURES"])
        content = (root / specimen["file"]).read_bytes()
        self.assertEqual(sha256(content).hexdigest(), specimen["sha256"])
        with ZipFile(BytesIO(content)) as document:
            source = document.read(specimen["object"])
        self.assertEqual(sha256(source).hexdigest(), specimen["object_sha256"])
        with olefile.OleFileIO(BytesIO(source)) as compound:
            with compound.openstream(specimen["stream"]) as stream:
                self.assertEqual(sha256(stream.read()).hexdigest(), specimen["stream_sha256"])

    def test_mathtype_stream_exists_in_legacy_word(self):
        """Подтвердить исходные байты нативной формулы в ObjectPool бинарного DOC."""
        import olefile

        specimen = _FIXTURES["legacy_native_equation"]
        root = Path(__file__).parent / "fixtures"
        content = (root / specimen["file"]).read_bytes()
        self.assertEqual(sha256(content).hexdigest(), specimen["sha256"])
        with olefile.OleFileIO(BytesIO(content)) as compound:
            (target,) = [parts for parts in compound.listdir()
                         if parts[0] == "ObjectPool" and parts[-1] == specimen["stream"]]
            with compound.openstream(target) as stream:
                self.assertEqual(sha256(stream.read()).hexdigest(), specimen["stream_sha256"])



@unittest.skipUnless(os.environ.get("MCP_RAG_PROBE_PDF") == "1", "требуются PDFium, Pillow и Tesseract")
class PdfDependencyTests(unittest.TestCase):
    """Проверить контрольные данные PDF непосредственно на CPU-зависимостях."""

    def test_crop_and_rotate_geometry(self):
        """Сопоставить PDF-рамку текста с соответствующими пикселями PDFium."""
        import pypdfium2 as pdfium

        data = _FIXTURES["hybrid_pdf"]
        with pdfium.PdfDocument(hybrid_pdf()) as document:
            with closing(document[data["digital_page"] - 1]) as page:
                self.assertEqual(page.get_rotation(), data["rotation"])
                self.assertEqual(page.get_bbox(), tuple(data["crop_box"]))
                with closing(page.get_textpage()) as layer:
                    text = layer.get_text_bounded()
                    self.assertIn(data["digital_text"], text)
                    self.assertIn(data["display_formula"], text)
                with closing(page.render(scale=1)) as bitmap:
                    position = bitmap.get_posconv(page)
                    corner_a = position.to_bitmap(86, 463)
                    corner_b = position.to_bitmap(272, 494)
                    x1, x2 = sorted((corner_a[0], corner_b[0]))
                    y1, y2 = sorted((corner_a[1], corner_b[1]))
                    self.assertTrue(0 <= x1 < x2 <= bitmap.width and 0 <= y1 < y2 <= bitmap.height)
                    cells = bitmap.to_pil().crop((x1, y1, x2, y2)).convert("L")
                    self.assertLess(cells.getextrema()[0], 45)

    def test_ocr_scan_only(self):
        """Получить значения со страницы без текстового слоя с помощью Tesseract."""
        import pypdfium2 as pdfium

        data = _FIXTURES["hybrid_pdf"]
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "scan.png"
            with pdfium.PdfDocument(hybrid_pdf()) as document:
                with closing(document[data["scan_page"] - 1]) as page:
                    with closing(page.get_textpage()) as text_page:
                        self.assertEqual(text_page.get_text_bounded(), "")
                    with closing(page.render(scale=2)) as bitmap:
                        bitmap.to_pil().save(path)
            text = subprocess.check_output([
                "/usr/bin/tesseract", str(path), "stdout", "-l", data["ocr_languages"], "--psm", "11",
            ], text=True, timeout=45)
        for marker in data["scan_markers"]:
            self.assertIn(marker, text)


@unittest.skipUnless(os.environ.get("MCP_RAG_PROBE_MODELS_ROOT"), "требуются локальные веса парсеров")
class ExtractionModelTests(unittest.TestCase):
    """Проверить совместимость закреплённых CPU-моделей на контрольных файлах."""

    def test_recovers_merged_cells_in_scanned_table(self):
        """Проверить обнаружение Docling и уточнение объединений по линиям и OCR ячеек."""
        from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            PdfPipelineOptions, TableFormerMode, TableStructureOptions, TesseractCliOcrOptions,
        )
        from docling.document_converter import DocumentConverter, PdfFormatOption
        import pypdfium2 as pdfium

        from mcp_rag_tool.extract.pdf_table_grid import ruled_table_cells

        specimen = _FIXTURES["hybrid_pdf"]
        scan_page = specimen["scan_page"]
        models = Path(os.environ["MCP_RAG_PROBE_MODELS_ROOT"])
        options = PdfPipelineOptions(
            artifacts_path=models / "docling",
            accelerator_options=AcceleratorOptions(num_threads=2, device=AcceleratorDevice.CPU),
            do_ocr=True,
            do_table_structure=True,
            ocr_options=TesseractCliOcrOptions(
                lang=["rus", "eng"], force_full_page_ocr=True,
                tesseract_cmd="/usr/bin/tesseract", path=str(models / "tessdata"), psm=11,
            ),
            table_structure_options=TableStructureOptions(
                mode=TableFormerMode.ACCURATE, do_cell_matching=True,
            ),
        )
        converter = DocumentConverter(format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=options),
        })
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "hybrid.pdf"
            path.write_bytes(hybrid_pdf())
            converted = converter.convert(path, page_range=(scan_page, scan_page)).document
            self.assertEqual(len(converted.tables), 1)
            table = converted.tables[0]
            self.assertEqual(table.prov[0].page_no, scan_page)
            self.assertTrue(any(
                cell.text.strip() == "42" and cell.start_col_offset_idx == 2
                for cell in table.data.table_cells
            ))

            # На этой странице единственная таблица занимает почти весь
            # растр. Восстанавливаем её сетку из полной области скана,
            # поскольку модель может обрезать верхнюю объединённую строку.
            with pdfium.PdfDocument(path) as document:
                with closing(document[scan_page - 1]) as page, closing(page.render(scale=2)) as bitmap:
                    image = bitmap.to_pil().convert("L")
            cells = ruled_table_cells(image)
            self.assertEqual(len(cells), len(specimen["scan_cells"]))
            cell_path = Path(temporary) / "cell.png"
            extracted = []
            for cell in cells:
                left, top, right, bottom = cell.box
                # Удаляем линии сетки из области OCR с отступом от края.
                margin = min(right - left, bottom - top) // 16
                image.crop((left + margin, top + margin, right - margin, bottom - margin)).save(cell_path)
                text = subprocess.check_output([
                    "/usr/bin/tesseract", str(cell_path), "stdout", "--tessdata-dir", str(models / "tessdata"),
                    "-l", specimen["ocr_languages"], "--psm", "6",
                ], text=True, timeout=45).strip()
                extracted.append([cell.row, cell.start_column, cell.end_column, text])
            self.assertEqual(extracted, specimen["scan_cells"])
            self.assertEqual(ruled_table_cells(image.rotate(6, fillcolor=255)), [])

    def test_paddle_formula_models_accept_local_inputs(self):
        """Загрузить локальные веса и проверить символьный выход распознавателя."""
        from PIL import Image, ImageDraw, ImageFont
        from paddleocr import FormulaRecognition, LayoutDetection

        models = Path(os.environ["MCP_RAG_PROBE_MODELS_ROOT"])
        image = Image.new("RGB", (560, 128), "white")
        font = ImageFont.truetype("DejaVuSerif.ttf", 68)
        ImageDraw.Draw(image).text((35, 14), "a = b + c", fill="black", font=font)
        settings = {"device": "cpu", "cpu_threads": 2, "enable_mkldnn": False}
        recognizer = FormulaRecognition(
            model_name="PP-FormulaNet_plus-S", model_dir=str(models / "PP-FormulaNet_plus-S"), **settings,
        )
        detector = LayoutDetection(
            model_name="PP-DocLayoutV2", model_dir=str(models / "PP-DocLayoutV2"), **settings,
        )
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "formula.png"
            image.save(path)
            (recognized,) = recognizer.predict(str(path), batch_size=1)
            (layout,) = detector.predict(str(path), batch_size=1)
        formula = recognized.json["res"]["rec_formula"]
        self.assertIn("=", formula)
        self.assertIn("+", formula)
        self.assertIsInstance(layout.json["res"]["boxes"], list)

    def test_detects_inline_and_display_on_one_page(self):
        """Найти обе формулы на растре и проверить отсутствие меток на обычных строках."""
        from paddleocr import FormulaRecognition, LayoutDetection
        from PIL import Image, ImageDraw, ImageFont

        specimen = _FIXTURES["formula_layout"]
        fixture = Path(__file__).parent / "fixtures" / specimen["file"]
        self.assertEqual(sha256(fixture.read_bytes()).hexdigest(), specimen["sha256"])
        models = Path(os.environ["MCP_RAG_PROBE_MODELS_ROOT"])
        settings = {"device": "cpu", "cpu_threads": 2, "enable_mkldnn": False}
        detector = LayoutDetection(
            model_name="PP-DocLayoutV2", model_dir=str(models / "PP-DocLayoutV2"), **settings,
        )
        recognizer = FormulaRecognition(
            model_name="PP-FormulaNet_plus-S", model_dir=str(models / "PP-FormulaNet_plus-S"), **settings,
        )
        (result,) = detector.predict(str(fixture), batch_size=1)
        display = [box["coordinate"] for box in result.json["res"]["boxes"]
                   if box["label"] == "display_formula"]
        self.assertEqual(len(display), 1)
        x1, y1, x2, y2 = display[0]
        left, top, right, bottom = specimen["display_extent"]
        self.assertTrue(x1 <= left < right <= x2 and y1 <= top < bottom <= y2, display)

        # Рамки эталона используются только в проверках после вывода,
        # а вырезки для распознавателя определяются по словам OCR.
        with TemporaryDirectory() as directory, Image.open(fixture) as image:
            accepted = []
            crop = Path(directory) / "candidate.png"
            for words in _ocr_lines(fixture, models / "tessdata"):
                for box in inline_candidates(words, image.size):
                    image.crop(box).save(crop)
                    (prediction,) = recognizer.predict(str(crop), batch_size=1)
                    latex = prediction.json["res"]["rec_formula"]
                    if confirms_inline_math(latex):
                        accepted.append((box, latex))
            self.assertEqual(len(accepted), 1, accepted)
            (x1, y1, x2, y2), latex = accepted[0]
            left, top, right, bottom = specimen["inline_extent"]
            self.assertTrue(x1 <= left < right <= x2 and y1 <= top < bottom <= y2, accepted)
            self.assertEqual(latex, specimen["inline_latex"])

            negative = Image.new("RGB", (1000, 210), "white")
            draw = ImageDraw.Draw(negative)
            font = ImageFont.truetype("DejaVuSerif.ttf", 31)
            for index, line in enumerate(specimen["negative_lines"]):
                draw.text((80, 25 + 52 * index), line, fill="black", font=font)
            negative_path = Path(directory) / "ordinary-prose.png"
            negative.save(negative_path)
            lines = _ocr_lines(negative_path, models / "tessdata")
            self.assertEqual(len(lines), len(specimen["negative_lines"]))
            self.assertFalse([box for words in lines for box in inline_candidates(words, negative.size)])


class DocumentParserTests(unittest.TestCase):
    """Проверить собственные извлекатели RAG на ранних эталонах."""

    def test_invalid_formula_ocr_keeps_preview_or_uses_visual_transcription(self):
        """Отбросить нарушенную структуру и сохранить растр при отсутствии корректной записи."""
        from time import monotonic
        from unittest.mock import Mock

        from PIL import Image

        from mcp_rag_tool.extract.pdf import FormulaModels, _formula_material

        specimen = _FIXTURES["formula_layout"]
        primary = specimen["malformed_display_ocr"]
        expected = specimen["display_latex"]
        transcribe = Mock(side_effect=[f"$${expected}$$", "UNREADABLE"])
        with Image.new("RGB", (64, 24), "white") as crop:
            models = FormulaModels(None, transcribe=transcribe)
            deadline = monotonic() + 10
            with patch.object(models, "recognize", side_effect=[primary, primary, specimen["inline_latex"]]):
                fixed = models.recognize_region(crop, deadline)
                self.assertEqual(fixed, expected)
                partial = _formula_material("display", crop, models.recognize_region(crop, deadline), 1)
                self.assertEqual(partial.issues, ("pdf_formula_unreadable",))
                self.assertIsNone(partial.facts["latex"])
                self.assertEqual(partial.location, {"page": 1})
                (preview,) = partial.representations
                self.assertEqual(preview.role, "preview")
                with Image.open(BytesIO(preview.data)) as restored:
                    self.assertEqual(restored.size, crop.size)
                self.assertEqual(models.recognize_region(crop, deadline), specimen["inline_latex"])
            self.assertEqual(transcribe.call_count, 2)

    def test_markdown_tables_formulas_and_snapshot_resources(self):
        """Сверить локатор, LaTeX, GFM-ячейки и диагностику вложений Markdown."""
        from mcp_rag_tool.extract.markdown import discover_images, extract_markdown, extract_text

        record = _FIXTURES["markdown_parser"]
        source = record["source"].encode()
        file = record["file"]
        assets = {record["present"]: b"sample image bytes"}
        self.assertEqual(list(discover_images(file, source)), record["targets"])
        materials = extract_markdown(file, source, assets)
        formulas = [item for item in materials if item.kind == "formula"]
        self.assertEqual([item.facts["latex"] for item in formulas], record["formulas"])
        self.assertEqual([item.facts["placement"] for item in formulas], ["inline", "display"])
        (table,) = [item for item in materials if item.kind == "table"]
        self.assertEqual([cell["text"] for cell in table.facts["cells"]], record["cells"])
        images = [item for item in materials if item.kind == "image"]
        self.assertEqual(images[0].representations[0].data, assets[record["present"]])
        self.assertEqual(images[1].issues, ("missing_attachment",))
        self.assertEqual(images[2].issues, ("external_attachment",))
        for item in extract_text(b"\xef\xbb\xbf" + source):
            start, end = item.location["start_byte"], item.location["end_byte"]
            self.assertEqual(source[start:end].decode(), item.text)

    def test_docx_omml_and_merged_table(self):
        """Прочитать нативную формулу, исходный XML и диапазон объединённой ячейки."""
        from time import monotonic

        from mcp_rag_tool.extract.word import extract_word

        raw = _FIXTURES["native_docx_parser"]["xml"].encode()
        with BytesIO() as buffer:
            with ZipFile(buffer, "w") as archive:
                archive.writestr("word/document.xml", raw)
            document = buffer.getvalue()
        materials = extract_word(document, suffix=".docx", max_unpacked_bytes=64 * 1024, deadline=monotonic() + 10)
        (formula,) = [item for item in materials if item.kind == "formula"]
        self.assertEqual(formula.facts["tokens"], "x+y")
        self.assertEqual(formula.location, {"part": "word/document.xml", "block": 1, "object": 1})
        self.assertIn(b"oMath", formula.representations[0].data)
        (table,) = [item for item in materials if item.kind == "table"]
        first = table.facts["cells"][0]
        self.assertEqual((first["row_start"], first["column_start"], first["column_end"]), (1, 1, 2))

    @unittest.skipUnless(os.environ.get("MCP_RAG_PROBE_WORD_FIXTURES"), "требуется контрольный объект MathType")
    def test_docx_keeps_original_equation_editor_stream_and_preview(self):
        """Сверить исходный OLE и Equation Native, полученные через разборщик Word."""
        from time import monotonic

        from mcp_rag_tool.extract.word import extract_word

        fixture = _FIXTURES["native_equation_object"]
        content = (Path(os.environ["MCP_RAG_PROBE_WORD_FIXTURES"]) / fixture["file"]).read_bytes()
        self.assertEqual(sha256(content).hexdigest(), fixture["sha256"])
        materials = extract_word(content, suffix=".docx", max_unpacked_bytes=1024 * 1024,
                                 deadline=monotonic() + 10)
        (equation,) = [item for item in materials if item.kind == "formula"]
        hashes = {sha256(item.data).hexdigest() for item in equation.representations if item.role == "original"}
        self.assertEqual(hashes, {fixture["object_sha256"], fixture["stream_sha256"]})
        self.assertTrue(any(item.role == "preview" for item in equation.representations))

    @unittest.skipUnless(os.environ.get("MCP_RAG_PROBE_WORD_FIXTURES") and os.environ.get("MCP_RAG_PROBE_WRITER") == "1",
                         "требуются контрольный OLE и изолированный Writer")
    def test_docx_converts_embedded_formula_at_original_anchor(self):
        """Получить читаемый OMML и сохранить исходные OLE и предпросмотр у одной формулы."""
        from time import monotonic

        from mcp_rag_tool.extract.word import extract_word

        specimen = _FIXTURES["native_equation_object"]
        source = (Path(os.environ["MCP_RAG_PROBE_WORD_FIXTURES"]) / specimen["file"]).read_bytes()
        records = extract_word(source, suffix=".docx", max_unpacked_bytes=1024 * 1024,
                               deadline=monotonic() + 20, recognize=lambda _: None)
        (equation,) = [item for item in records if item.kind == "formula"]
        self.assertEqual(equation.location, {"part": "word/document.xml", "block": 1, "object": 1})
        self.assertEqual(equation.facts["program"], specimen["program"])
        self.assertEqual(equation.facts["tokens"], specimen["tokens"])
        self.assertEqual(equation.facts["notation"], "omml")
        self.assertEqual(equation.facts["linear"], specimen["linear"])
        self.assertEqual({rep.role for rep in equation.representations}, {"original", "preview", "structured"})
        self.assertEqual({sha256(rep.data).hexdigest() for rep in equation.representations if rep.role == "original"},
                         {specimen["object_sha256"], specimen["stream_sha256"]})

    @unittest.skipUnless(os.environ.get("MCP_RAG_PROBE_MODELS_ROOT"), "требуются локальные веса PDF-моделей")
    def test_pdf_extractor_returns_scanned_grid_and_page_only_locations(self):
        """Извлечь реальный гибридный PDF через входную функцию пакета."""
        from time import monotonic

        from mcp_rag_tool.config import ExtractConfig
        from mcp_rag_tool.extract.pdf import extract_pdf

        models = Path(os.environ["MCP_RAG_PROBE_MODELS_ROOT"])
        config = ExtractConfig(models / "docling", models / "PP-DocLayoutV2", models / "PP-FormulaNet_plus-S",
                               models / "tessdata", ())
        records = extract_pdf(hybrid_pdf(), config, max_pages=2, deadline=monotonic() + 120)
        self.assertTrue(any(item.kind == "text" and item.location == {"page": 1} for item in records), records)
        self.assertTrue(all(set(item.location) == {"page"} for item in records))
        specimen = _FIXTURES["hybrid_pdf"]
        self.assertTrue(any(item.kind == "text" and item.location == {"page": specimen["scan_page"]}
                            and specimen["scan_phrase"] in item.text for item in records))
        tables = [record for record in records if record.kind == "table" and record.location == {"page": 2}]
        self.assertEqual(len(tables), 1)
        cells = tables[0].facts["cells"]
        self.assertEqual([(cell["row_start"] - 1, cell["column_start"] - 1, cell["column_end"], cell["text"])
                          for cell in cells], [tuple(item) for item in specimen["scan_cells"]])

    @unittest.skipUnless(os.environ.get("MCP_RAG_PROBE_MODELS_ROOT"), "требуются локальные веса PDF-моделей")
    def test_pdf_extractor_retains_inline_and_display(self):
        """Пропустить эталонный растр формул через полный разбор одной страницы PDF."""
        from time import monotonic

        from PIL import Image

        from mcp_rag_tool.config import ExtractConfig
        from mcp_rag_tool.extract.pdf import extract_pdf

        models = Path(os.environ["MCP_RAG_PROBE_MODELS_ROOT"])
        config = ExtractConfig(models / "docling", models / "PP-DocLayoutV2", models / "PP-FormulaNet_plus-S",
                               models / "tessdata", ())
        fixture = Path(__file__).parent / "fixtures" / _FIXTURES["formula_layout"]["file"]
        with Image.open(fixture) as source, BytesIO() as pdf:
            source.convert("RGB").save(pdf, format="PDF", resolution=144, quality=100)
            result = extract_pdf(pdf.getvalue(), config, max_pages=1, deadline=monotonic() + 120)
        formulas = [item for item in result if item.kind == "formula"]
        by_type = {item.facts["placement"]: item for item in formulas}
        self.assertTrue({"inline", "display"} <= by_type.keys())
        self.assertEqual(by_type["inline"].facts["latex"], _FIXTURES["formula_layout"]["inline_latex"])
        self.assertTrue(all(item.location == {"page": 1} for item in formulas))
        self.assertTrue(all(item.representations[0].role == "preview" for item in formulas))


def _write_document_matrix(root: Path, word_fixtures: Path) -> list[str]:
    """Создать исходники корпуса и сверить внешние байты до импорта."""
    from PIL import Image, ImageDraw

    fixtures = Path(__file__).parent / "fixtures"
    files = []
    for key, directory in (
        ("legacy_equation_package", word_fixtures), ("legacy_native_equation", fixtures),
        ("native_equation_object", word_fixtures), ("raster_word", fixtures),
    ):
        specimen = _FIXTURES[key]
        name = specimen["file"]
        data = (directory / name).read_bytes()
        if sha256(data).hexdigest() != specimen["sha256"]:
            raise ValueError(f"fixture hash mismatch for {name}")
        (root / name).write_bytes(data)
        files.append(name)
    with ZipFile(root / "omml.docx", "w") as package:
        package.writestr("word/document.xml", _FIXTURES["native_docx_parser"]["xml"].encode())
    # Второе имя приложения встречается в полях OOXML. Поток Equation
    # Native и его оригинальный предпросмотр сохраняются побайтово.
    with ZipFile(root / _FIXTURES["native_equation_object"]["file"]) as original:
        with ZipFile(root / "mathtype-progid.docx", "w") as derived:
            for name in original.namelist():
                content = original.read(name)
                if name == "word/document.xml":
                    content = content.replace(b'ProgID="Equation.3"', b'ProgID="MathType.Equation.6"')
                derived.writestr(name, content)
    # Проверенный по SHA-256 образец MathType экспортируется в старый
    # формат в той же песочнице. В тесте индексации сверяется исходный
    # поток Equation Native, сохранившийся в полученном DOC.
    with TemporaryDirectory() as temporary:
        output = Path(temporary)
        command = office_runtime._sandbox_command(root / "mathtype.docx", output)
        subprocess.run([
            *command[:command.index("--") + 1], office_runtime._WRITER,
            "-env:UserInstallation=file:///tmp/fixture-profile", "--headless",
            "--convert-to", "doc:MS Word 97", "--outdir", "/work/output", "/work/mathtype.docx",
        ], check=True, timeout=30, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        (root / "mathtype.doc").write_bytes((output / "mathtype.doc").read_bytes())

    (root / "scientific.pdf").write_bytes(scientific_pdf())
    (root / "hybrid.pdf").write_bytes(hybrid_pdf(with_figure=True))
    with _table_bitmap() as scan:
        scan.convert("RGB").save(root / "scan.pdf", format="PDF", resolution=144, quality=100)
    with Image.open(fixtures / _FIXTURES["formula_layout"]["file"]) as layout:
        layout.convert("RGB").save(root / "formulas.pdf", format="PDF", resolution=144, quality=100)
    plain = _FIXTURES["plain_text"]
    # BOM и большой исходник позволяют проверить точные байты, включая
    # сборку частей больше стандартного диапазона rag_get.
    (root / "observations.txt").write_bytes(
        b"\xef\xbb\xbf" + ((plain["first_line"] + "\n") * plain["repeat_lines"]).encode(),
    )
    markdown = _FIXTURES["markdown_parser"]
    notes = root / markdown["file"]
    notes.parent.mkdir()
    notes.write_text(markdown["source"], encoding="utf-8")
    with Image.new("RGB", (320, 160), "white") as plot:
        draw = ImageDraw.Draw(plot)
        draw.ellipse((30, 35, 116, 121), fill="#2452cc")
        draw.line((137, 78, 260, 78), fill="black", width=9)
        draw.polygon(((267, 55), (300, 78), (267, 101)), fill="black")
        plot.save(root / markdown["present"])
    return [*files, "omml.docx", "mathtype-progid.docx", "mathtype.doc", "scientific.pdf", "hybrid.pdf", "scan.pdf",
            "formulas.pdf", "observations.txt", markdown["file"]]


@unittest.skipUnless(
    all(os.environ.get(key) for key in (
        "MCP_RAG_PROBE_LLAMA", "MCP_RAG_PROBE_MODELS_ROOT", "MCP_RAG_PROBE_WORD_FIXTURES",
    )) and os.environ.get("MCP_RAG_PROBE_WRITER") == "1",
    "требуются локальные модели, закреплённые Word-файлы и изолированный Writer",
)
class DocumentIndexTests(QdrantFixture):
    """Пройти матрицу T017 через хост MCP с реальными SQLite, Qdrant и моделями."""

    def test_documents_index_and_round_trip_by_id(self):
        """Сверить публикацию, точные представления, локаторы и отчёт частичного PDF."""
        import asyncio
        from contextlib import ExitStack
        import socket
        from time import monotonic

        import httpx2
        from mcp import Client
        from mcp.client.streamable_http import streamable_http_client
        from PIL import Image

        from mcp_rag_tool.acceptance import _formula_key
        from mcp_rag_tool.admin import init_corpus
        from mcp_rag_tool.check import preflight
        from mcp_rag_tool.config import load_config
        from mcp_rag_tool.index import _expected_payloads, index_file
        from mcp_rag_tool.model_runtime import ROLES, launch, stop
        from mcp_rag_tool.sqlite_store import open_store
        from test_tools import _server

        fixtures = Path(__file__).resolve().parent / "fixtures"
        bundle = Path(os.environ["MCP_RAG_PROBE_LLAMA"]).resolve()
        models = Path(os.environ["MCP_RAG_PROBE_MODELS_ROOT"]).resolve()
        word = Path(os.environ["MCP_RAG_PROBE_WORD_FIXTURES"]).resolve()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, state = root / "sources", root / "state"
            source.mkdir(mode=0o700)
            state.mkdir(mode=0o700)
            files = _write_document_matrix(source, word)
            runtime = state / "runtime"
            isolated_file = root / "outside.txt"
            isolated_file.write_text("outside the trusted source root", encoding="utf-8")
            (source / "outside.txt").symlink_to(isolated_file)
            with ExitStack() as stack:
                bound = [stack.enter_context(socket.socket()) for _ in ROLES]
                for sock in bound:
                    sock.bind(("127.0.0.1", 0))
                endpoints = [f"http://127.0.0.1:{sock.getsockname()[1]}" for sock in bound]

            def quoted(value) -> str:
                """Записать путь или адрес в TOML без изменения специальных символов."""
                return json.dumps(str(value), ensure_ascii=False)

            rag = root / "rag.toml"
            rag.write_text(f"""
config_version = 1
source_root = {quoted(source)}
state_dir = {quoted(state)}
diagnostics_path = {quoted(root / 'log.jsonl')}
[qdrant]
url = {quoted(self.url)}
api_key_file = {quoted(self.store.config.api_key_file)}
[inference]
embed_url = {quoted(endpoints[0])}
rerank_url = {quoted(endpoints[1])}
describe_url = {quoted(endpoints[2])}
artifact_lock = {quoted(fixtures / 'artifacts.lock.json')}
runtime_dir = {quoted(runtime)}
[extract]
docling_model_dir = {quoted(models / 'docling')}
layout_model_dir = {quoted(models / 'PP-DocLayoutV2')}
formula_model_dir = {quoted(models / 'PP-FormulaNet_plus-S')}
tessdata_dir = {quoted(models / 'tessdata')}
""", encoding="utf-8")
            config = load_config(rag)
            manifest = fixtures.parents[1] / "rag-module.json"
            mcp = root / "mcp.toml"
            mcp.write_text(f"""
config_version = 1
grants = ["rag.index", "rag.read"]
[[modules]]
manifest = {quoted(manifest)}
[execution]
timeout_seconds = 240
""", encoding="utf-8")

            async def call(client: Client, tool: str, arguments: dict) -> dict:
                """Принять структурированный ответ SDK и сохранить контекст при отказе."""
                result = await client.call_tool(tool, arguments)
                self.assertFalse(result.is_error, (tool, arguments, result.content))
                return result.structured_content

            async def read_bytes(client: Client, identity: str, *, view: str = "content", rep: dict | None = None):
                """Собрать части до конца и сверить контрольную сумму с метаданными."""
                query = {"id": identity, "view": view}
                if rep is not None:
                    query["representation_id"] = rep["representation_id"]
                data = bytearray()
                parts = 0
                while True:
                    part = await call(client, "rag_get", query)
                    self.assertEqual(part["offset"], len(data))
                    data.extend(b64decode(part["data_base64"], validate=True))
                    parts += 1
                    if part["next_offset"] is None:
                        break
                    self.assertGreater(part["next_offset"], query.get("offset", -1))
                    query["offset"] = part["next_offset"]
                digest = sha256(data).hexdigest()
                self.assertEqual(digest, part["sha256"])
                if rep is not None:
                    self.assertEqual((digest, len(data)), (rep["sha256"], rep["size"]))
                return bytes(data), parts

            async def representations(client: Client, metadata: dict, *, role: str, mime: str | None = None) -> list:
                """Прочитать представления указанной роли и MIME из публичной выдачи."""
                items = [item for item in metadata["representations"]
                         if item["role"] == role and (mime is None or item["mime"] == mime)]
                self.assertTrue(items, (metadata["file"], metadata["kind"], role, mime))
                return [(await read_bytes(client, metadata["id"], rep=item))[0] for item in items]

            def confirmed_materials(version: str, generation: str) -> tuple:
                """Сверить поисковые записи активной версии с точками той же коллекции."""
                with open_store(state, readonly=True) as db:
                    rows = db.execute("SELECT material_id, kind, text FROM materials WHERE version_id = ?", (version,)).fetchall()
                    expected = _expected_payloads(db, generation, version)
                    entries = db.execute("SELECT count(*) FROM search_entries WHERE version_id = ?", (version,)).get
                    collection = db.execute("SELECT collection FROM generations WHERE generation_id = ?", (generation,)).get
                self.assertTrue(expected, version)
                self.assertEqual(len(expected), entries, version)
                self.store.verify_expected(collection, expected, monotonic() + 20)
                return rows, {payload["material_id"] for payload in expected.values()}

            async def check_word(client: Client, name: str, metadata: list[dict], report: dict) -> None:
                """Сверить исходное вложение, якорь и читаемую запись формул Word."""
                formulas = [item for item in metadata if item["kind"] == "formula"]
                (formula,) = formulas
                if name == _FIXTURES["raster_word"]["file"]:
                    raster = _FIXTURES["raster_word"]
                    (picture,) = [item for item in metadata if item["kind"] == "image"]
                    self.assertNotEqual(formula["id"], picture["id"])
                    for item, anchor in ((formula, raster["formula_anchor"]), (picture, raster["image_anchor"])):
                        self.assertEqual(item["location"], anchor)
                        (png,) = await representations(client, item, role="original", mime="image/png")
                        with Image.open(BytesIO(png)) as decoded:
                            self.assertGreater(decoded.width * decoded.height, 0)
                    warning = next(issue for issue in report["issues"] if issue["code"] == "native_formula_absent")
                    self.assertEqual(warning["material_id"], formula["id"])
                    self.assertEqual(warning["location"], raster["formula_anchor"])
                    self.assertTrue(set(warning["representation_ids"]) <= {
                        rep["representation_id"] for rep in formula["representations"]
                    })
                    return
                (omml,) = await representations(client, formula, role="structured", mime="application/xml")
                self.assertIn(b"oMath", omml)
                self.assertEqual({key: formula["location"][key] for key in ("part", "block", "object")},
                                 {"part": "word/document.xml", "block": 1, "object": 1})
                if name == "omml.docx":
                    self.assertIn("x+y", formula["description"])
                    (table,) = [item for item in metadata if item["kind"] == "table"]
                    (raw,) = await representations(client, table, role="structured")
                    (cell,) = json.loads(raw)["cells"]
                    self.assertEqual((cell["text"], cell["column_start"], cell["column_end"]), ("Header", 1, 2))
                    return
                hashes = {sha256(raw).hexdigest() for raw in await representations(client, formula, role="original")}
                if name.endswith(".docx"):
                    specimen = _FIXTURES["native_equation_object"]
                    self.assertIn(specimen["linear"], formula["description"])
                    self.assertEqual(hashes, {specimen["object_sha256"], specimen["stream_sha256"]})
                    (preview,) = await representations(client, formula, role="preview", mime="image/emf")
                    self.assertEqual(preview[40:44], b" EMF")
                elif name == "mathtype.doc":
                    self.assertIn(_FIXTURES["native_equation_object"]["stream_sha256"], hashes)
                    self.assertIn(_FIXTURES["native_equation_object"]["linear"], formula["description"])
                else:
                    key = "legacy_equation_package" if name == _FIXTURES["legacy_equation_package"]["file"] else "legacy_native_equation"
                    self.assertIn(_FIXTURES[key]["stream_sha256"], hashes)
                    self.assertIn(_FIXTURES[key]["linear"], formula["description"])

            async def check_pdf(client: Client, name: str, metadata: list[dict], rows: list) -> None:
                """Проверить точность таблиц, формул и рисунков с локаторами страниц."""
                self.assertTrue(all(set(item["location"]) == {"page"} for item in metadata))
                if name == "formulas.pdf":
                    formulas = {item["placement"]: item for item in metadata if item["kind"] == "formula"}
                    self.assertEqual(set(formulas), {"inline", "display"})
                    self.assertNotEqual(formulas["inline"]["id"], formulas["display"]["id"])
                    for placement, item in formulas.items():
                        self.assertEqual(item["location"], {"page": 1})
                        (structure,) = await representations(client, item, role="structured")
                        actual = _formula_key(json.loads(structure)["latex"])
                        self.assertEqual(actual, _formula_key(_FIXTURES["formula_layout"][placement + "_latex"]))
                        self.assertIn(actual, _formula_key(item["description"]))
                        (png,) = await representations(client, item, role="preview")
                        with Image.open(BytesIO(png)) as bitmap:
                            self.assertGreater(bitmap.width * bitmap.height, 100)
                    return
                if name in ("hybrid.pdf", "scan.pdf"):
                    hybrid = _FIXTURES["hybrid_pdf"]
                    page = hybrid["scan_page"] if name == "hybrid.pdf" else 1
                    (table,) = [item for item in metadata if item["kind"] == "table"]
                    self.assertEqual(table["location"], {"page": page})
                    (table_bytes,) = await representations(client, table, role="structured")
                    found = [[cell["row_start"] - 1, cell["column_start"] - 1, cell["column_end"], cell["text"]]
                             for cell in json.loads(table_bytes)["cells"]]
                    self.assertEqual(found, hybrid["scan_cells"])
                    self.assertIn("42", table["description"])
                    text_ids = {identity for identity, kind, text in rows if kind == "text"
                                and hybrid["scan_phrase"] in text}
                    self.assertTrue(any(item["id"] in text_ids and item["location"] == {"page": page}
                                        for item in metadata))
                if name in ("scientific.pdf", "hybrid.pdf"):
                    figures = [item for item in metadata if item["kind"] == "image" and item["location"] == {"page": 1}]
                    raster = next(item for item in figures if any(rep["role"] == "original" for rep in item["representations"]))
                    (png,) = await representations(client, raster, role="original", mime="image/png")
                    with Image.open(BytesIO(png)) as bitmap:
                        self.assertEqual(bitmap.size, (300, 100))
                        self.assertEqual(list(bitmap.convert("RGB").getpixel((56, 50))), _FIXTURES["scientific_pdf"]["raster_pixel"])
                    if name == "scientific.pdf":
                        (vector,) = [item for item in figures if item["id"] != raster["id"]]
                        self.assertTrue(any(_FIXTURES["scientific_pdf"]["title"] in text
                                            for _, kind, text in rows if kind == "text"))
                        (preview,) = await representations(client, vector, role="preview", mime="image/png")
                        with Image.open(BytesIO(preview)) as chart:
                            self.assertGreater(chart.width * chart.height, 1000)
                        self.assertIn("bar", vector["description"].casefold())
                        self.assertIn("blue", raster["description"].casefold())

            async def check_matrix(url: str, generation: str):
                """Импортировать эталоны и прочитать объекты по ID, полученным из индекса."""
                async with httpx2.AsyncClient(timeout=245, trust_env=False) as http:
                    async with Client(streamable_http_client(url, http_client=http), cache=None) as client:
                        for unsafe in ("../outside.txt", "outside.txt"):
                            denied = await client.call_tool("rag_index", {"file": unsafe})
                            self.assertTrue(denied.is_error)
                        legacy = _FIXTURES["legacy_native_equation"]["file"]
                        with (patch("mcp_rag_tool.extract.word.convert_word_snapshot",
                                    side_effect=office_runtime.OfficeRuntimeError("office_isolation_or_conversion")),
                              self.assertRaisesRegex(office_runtime.OfficeRuntimeError, "office_isolation_or_conversion")):
                            await asyncio.to_thread(index_file, config, legacy, "normal", True, monotonic() + 20)
                        with open_store(state, readonly=True) as db:
                            self.assertIsNone(db.execute(
                                "SELECT active_version_id FROM sources WHERE file = ?", (legacy,),
                            ).get)
                        for name in files:
                            with self.subTest(file=name):
                                report = await call(client, "rag_index", {"file": name})
                                version = report["active_version_id"]
                                self.assertTrue(version, report)
                                rows, searchable = await asyncio.to_thread(confirmed_materials, version, generation)
                                metadata = [await call(client, "rag_get", {"id": identity}) for identity, _, _ in rows]
                                self.assertEqual({item["version_id"] for item in metadata}, {version})
                                self.assertEqual({item["file"] for item in metadata}, {name})
                                self.assertTrue(all(item["id"] in searchable for item in metadata if item.get("description")))
                                raw_report, _ = await read_bytes(client, report["report_id"], view="report")
                                full = json.loads(raw_report)
                                self.assertEqual(full["active_version_id"], version)
                                if name.endswith((".doc", ".docx")):
                                    await check_word(client, name, metadata, full)
                                elif name.endswith(".pdf"):
                                    await check_pdf(client, name, metadata, rows)
                                elif name == "observations.txt":
                                    raw, parts = await read_bytes(client, version)
                                    self.assertEqual(raw, (source / name).read_bytes())
                                    self.assertGreater(parts, 1)
                                    self.assertIn(_FIXTURES["plain_text"]["first_line"], rows[0][2])
                                else:
                                    markdown = _FIXTURES["markdown_parser"]
                                    image = next(item for item in metadata if item["kind"] == "image" and item["representations"])
                                    (raw,) = await representations(client, image, role="original")
                                    self.assertEqual(raw, (source / markdown["present"]).read_bytes())
                                    formulas = [item for item in metadata if item["kind"] == "formula"]
                                    self.assertEqual({item["placement"] for item in formulas}, {"inline", "display"})
                                    self.assertEqual({issue["code"] for issue in full["issues"] if issue["kind"] == "image"}
                                                     & {"missing_attachment", "external_attachment"},
                                                     {"missing_attachment", "external_attachment"})

                        damaged = "complex-partial.pdf"
                        (source / damaged).write_bytes((source / "formulas.pdf").read_bytes())
                        # Смоделировать недоступный результат второго распознавания
                        # на настоящем сложном PDF. Парсинг, запись и чтение штатные.
                        with patch("mcp_rag_tool.index.transcribe_formula", return_value="UNREADABLE"):
                            partial = await asyncio.to_thread(index_file, config, damaged, "normal", True, monotonic() + 180)
                        self.assertEqual(partial["status"], "partial")
                        self.assertTrue(partial["published"])
                        version = partial["active_version_id"]
                        _, searchable = await asyncio.to_thread(confirmed_materials, version, generation)
                        raw_report, _ = await read_bytes(client, partial["report_id"], view="report")
                        failure = next(item for item in json.loads(raw_report)["issues"]
                                       if item["code"] == "pdf_formula_unreadable")
                        self.assertEqual((failure["kind"], failure["location"]), ("formula", {"page": 1}))
                        self.assertNotIn(failure["material_id"], searchable)
                        saved = await call(client, "rag_get", {"id": failure["material_id"]})
                        self.assertEqual((saved["kind"], saved["location"], saved["placement"]),
                                         ("formula", {"page": 1}, "display"))
                        (preview,) = saved["representations"]
                        self.assertEqual(failure["representation_ids"], [preview["representation_id"]])
                        png, _ = await read_bytes(client, saved["id"], rep=preview)
                        with Image.open(BytesIO(png)) as crop:
                            self.assertGreater(crop.width * crop.height, 1000)

            try:
                launch(config, bundle, "cpu", endpoints[3])
                preflight(config, "cpu", endpoints[3])
                generation = init_corpus(config, monotonic() + 30)["generation_id"]
                with _server(mcp, rag) as url:
                    asyncio.run(check_matrix(url, generation))
            finally:
                if runtime.is_dir():
                    stop(runtime)
