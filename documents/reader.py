"""Определение формата по содержимому. Чтение без запуска Word и макросов."""
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

from lxml import etree, html

from documents.docx_reader import Block, read_docx
from documents.pdf_reader import read_pdf

EXTENSIONS = {".doc", ".docx", ".docm", ".dot", ".dotx", ".dotm", ".rtf", ".pdf",
              ".odt", ".xml", ".htm", ".html", ".txt"}
_OLE = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_WORD_TYPE = b"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
_WORD_TYPES = (
    b"application/vnd.ms-word.document.macroEnabled.main+xml",
    b"application/vnd.ms-word.template.macroEnabledTemplate.main+xml",
    b"application/vnd.openxmlformats-officedocument.wordprocessingml.template.main+xml",
)
_FIELD = re.compile(r'\bHYPERLINK\s+"[^"\r\n]*"(?:\s+\\[lot]\s+"[^"\r\n]*")?\s*', re.I)


def _paragraphs(text):
    return [Block(line.strip()) for line in text.splitlines() if line.strip()]


def _markup(data):
    parser = etree.XMLParser(resolve_entities=False, no_network=True)
    root = etree.fromstring(data, parser)
    # Word 2003 XML, Flat OPC и ODT. Не загружаем внешние части и объекты.
    parts = root.xpath("//*[local-name()='body']")
    if not parts:
        raise ValueError("нет основного текста Word или OpenDocument")
    blocks = []
    for element in parts[0].xpath(".//*[local-name()='p' or local-name()='h']"):
        runs = element.xpath(".//*[local-name()='t' and not(ancestor::*[local-name()='del'])]")
        text = "".join(run.text or "" for run in runs) if runs else "".join(element.itertext())
        if text.strip():
            blocks.append(Block(text.strip()))
    return blocks


def _word_archive(data):
    with ZipFile(BytesIO(data)) as archive:
        if sum(item.file_size for item in archive.infolist()) > 256 * 1024 * 1024:
            raise ValueError("слишком большой распакованный документ")
        if "content.xml" in archive.namelist():
            return _markup(archive.read("content.xml"))
        types = archive.read("[Content_Types].xml")
        if "word/document.xml" in archive.namelist():
            main = archive.read("word/document.xml")
            if b"http://purl.oclc.org/ooxml/wordprocessingml/main" in main[:8192]:
                return _markup(main)
        if any(t in types for t in _WORD_TYPES):
            # python-docx ожидает тип DOCX для основной части. Исходный файл не меняем.
            for content_type in _WORD_TYPES:
                types = types.replace(content_type, _WORD_TYPE)
            output = BytesIO()
            with ZipFile(output, "w", ZIP_DEFLATED) as copy:
                for name in archive.namelist():
                    copy.writestr(name, types if name == "[Content_Types].xml" else archive.read(name))
            data = output.getvalue()
    return read_docx(data)


def _decode(data):
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1251")


def _html(text):
    root = html.fromstring(text, parser=html.HTMLParser(no_network=True))
    for node in root.xpath("//script|//style|//head|//del|//noscript"):
        node.drop_tree()
    for node in root.xpath("//br|//p|//div|//h1|//h2|//h3|//h4|//li|//tr|//td"):
        node.tail = "\n" + (node.tail or "")
    return _paragraphs(root.text_content())


def read_document(data: bytes, filename: str) -> list[Block]:
    suffix = Path(filename).suffix.lower()
    if data.startswith(b"PK"):
        blocks = _word_archive(data)
    elif data.startswith(_OLE):
        from legacy_doc import extract_text

        blocks = _paragraphs(_FIELD.sub("", extract_text(data).text))
    elif b"%PDF-" in data[:1024]:
        blocks = read_pdf(data)
    else:
        text = _decode(data).strip()
        if text.startswith(r"{\rtf"):
            from striprtf.striprtf import rtf_to_text

            blocks = _paragraphs(rtf_to_text(text, encoding="cp1251"))
        elif re.search(r"<(?:!doctype\s+html|html\b|head\b|body\b|p\b|div\b)", text[:4096], re.I):
            blocks = _html(text)
        elif text.startswith("<") and (suffix == ".xml" or "word" in text[:1024].lower()):
            blocks = _markup(data)
        elif suffix in {".doc", ".dot", ".txt"} and "\x00" not in text and (
                suffix == ".txt" or re.search(r"кодекс|статья\s+\d+|федеральный закон|ук рф", text, re.I)):
            blocks = _paragraphs(text)
        else:
            raise ValueError("неизвестный или повреждённый формат")
    if not any(re.search(r"[а-яёa-z]{2}", block.text, re.I) for block in blocks):
        raise ValueError("нет доступного текста в документе")
    return blocks
