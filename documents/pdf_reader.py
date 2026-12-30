"""Чтение PDF с текстовым слоем и локальное распознавание страниц-сканов."""
import asyncio
from collections import Counter
import logging
import re
import shutil
import subprocess
import sys
import unicodedata

from documents.docx_reader import Block
from documents.structure import SECTION

logger = logging.getLogger(__name__)


async def _windows_ocr(image):
    from winrt.windows.globalization import Language
    from winrt.windows.graphics.imaging import BitmapAlphaMode, BitmapPixelFormat, SoftwareBitmap
    from winrt.windows.media.ocr import OcrEngine
    from winrt.windows.storage.streams import DataWriter

    engine = OcrEngine.try_create_from_language(Language("ru"))
    if not engine:
        raise RuntimeError("В Windows не установлен русский язык распознавания текста")
    with DataWriter() as writer:
        writer.write_bytes(image.convert("RGBA").tobytes("raw", "BGRA"))
        with SoftwareBitmap.create_copy_from_buffer(
            writer.detach_buffer(), BitmapPixelFormat.BGRA8, *image.size, BitmapAlphaMode.IGNORE
        ) as bitmap:
            result = await engine.recognize_async(bitmap)
            return "\n".join(line.text for line in result.lines)


def _recognize(page):
    from io import BytesIO

    scale = min(3.0, 3600 / max(page.get_size()))
    bitmap = page.render(scale=scale)
    try:
        image = bitmap.to_pil()
        if sys.platform == "win32":
            try:
                return asyncio.run(_windows_ocr(image))
            except (ImportError, OSError, RuntimeError) as exc:
                logger.warning("Распознавание Windows недоступно: %s", exc)
        if engine := shutil.which("tesseract"):
            with BytesIO() as data:
                image.save(data, format="PNG")
                proc = subprocess.run([engine, "stdin", "stdout", "-l", "rus"], input=data.getvalue(),
                                      capture_output=True, timeout=90, check=True)
                return proc.stdout.decode("utf-8")
        raise ValueError("Для скана нужен русский OCR Windows, Tesseract с языком rus или PDF с текстом")
    finally:
        bitmap.close()


def _read_pages(data):
    import pypdfium2 as pdfium

    with pdfium.PdfDocument(data) as document:
        for i in range(len(document)):
            page = document[i]
            try:
                text_page = page.get_textpage()
                try:
                    text = text_page.get_text_bounded()
                finally:
                    text_page.close()
                if not re.search(r"[а-яёa-z]{3}", text, re.I) and any(
                    obj.type == pdfium.raw.FPDF_PAGEOBJ_IMAGE for obj in page.get_objects()
                ):
                    logger.warning("PDF, стр. %d. Распознаю скан, возможны ошибки в тексте и числах", i + 1)
                    text = _recognize(page)
                    if not re.search(r"[а-яёa-z]{3}", text, re.I):
                        raise ValueError(f"не удалось распознать текст на странице {i + 1}")
                yield [" ".join(line.split()) for line in text.splitlines() if line.strip()]
            finally:
                page.close()


_PAGE_NUMBER = re.compile(r"^(?:(?:стр(?:аница)?\.?|лист)\s*)?\d+(?:\s*(?:из|/)\s*\d+)?$", re.I)
_NEW_PARAGRAPH = re.compile(
    r"^(?:\d+(?:\.\d+)*[.)](?:\s|$)|[а-яёa-z](?:\.\d+)*\)(?:\s|$)|примечани[ея]\b|комментари[ий]\b|"
    r"\(?(?:в ред\.|ред\. от|в редакции|введен\w* )|наказыва[ею]тся\b|"
    r"принят[аоы]?\s+(?:государственной|госдумой)|одобрен[аоы]?\s+советом|"
    r"(?:общая|особенная) часть\b|список изменяющих\b)", re.I,
)
_UNFINISHED = re.compile(r"(?:\b(?:в|на|к|с|из|за|под|для|или|либо|и|а также|от|которой|которых)\b|[,-])$", re.I)
_PROPER_NAME = re.compile(r"^(?:Российской|России|Федерации|РФ)\b")


def pdf_blocks(pages):
    """Соединяем строки в абзацы, сохраняя заголовки, части и буквенные пункты."""
    pages = [lines for lines in pages if lines]
    margins = Counter(line for lines in pages for line in set(lines[:3] + lines[-3:]))
    paragraph = ""
    for page_no, lines in enumerate(pages):
        for i, line in enumerate(lines):
            if i < 3 or i >= len(lines) - 3:
                if _PAGE_NUMBER.fullmatch(line) or re.match(r"^(?:www\.consultant\.ru|КонсультантПлюс$|"
                                                           r"Дата сохранения|Документ предоставлен)", line, re.I):
                    continue
                if margins[line] >= max(2, len(pages) * 0.6) and not SECTION.match(line) and (
                        i >= len(lines) - 2 or (page_no and i < 3)):
                    if re.search(r"кодекс|ред\. от|https?://|www\.|КонсультантПлюс", line, re.I):
                        continue
            # В некоторых встроенных шрифтах PDFium возвращает мягкий дефис
            # даже внутри номера закона. Перенос в конце строки обрабатываем ниже.
            line = unicodedata.normalize("NFC", line).replace("\u00ad", "-")
            heading = SECTION.match(paragraph)
            split = (SECTION.match(line) or _NEW_PARAGRAPH.match(line)
                     or (heading and line[0].isupper() and len(paragraph) > heading.end() + 2
                         and not _UNFINISHED.search(paragraph) and not _PROPER_NAME.match(line))
                     or (paragraph.endswith((".", "!", "?", ";", ":"))
                         and not re.search(r"(?:\bг|\bст|ред|руб|тыс|ФЗ от \d+)\.$", paragraph, re.I)))
            if heading and not paragraph[heading.end():].strip(" .:-") and not SECTION.match(line):
                split = False
            if re.fullmatch(r"(?:\d+(?:\.\d+)*[.)]|[а-яё]\))", paragraph, re.I):
                split = False
            if paragraph and split:
                yield Block(paragraph)
                paragraph = ""
            if paragraph.endswith("-") and line[0].islower() and not paragraph.endswith(" -"):
                paragraph = paragraph[:-1] + line
            else:
                paragraph = (paragraph + " " + line).strip()
    if paragraph:
        yield Block(paragraph)


def read_pdf(data):
    return list(pdf_blocks(_read_pages(data)))
