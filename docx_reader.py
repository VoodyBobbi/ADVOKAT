"""Чтение видимого текста Word в порядке следования блоков документа."""
from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO
import re

from docx import Document
from docx.oxml import parse_xml
from docx.oxml.ns import qn


@dataclass(frozen=True)
class Block:
    text: str
    kind: str = "paragraph"
    level: int | None = None


def _value(node, path, default=""):
    child = node.find(qn("w:" + path)) if node is not None else None
    return child.get(qn("w:val"), default) if child is not None else default


def _counter(n, fmt):
    if fmt in ("lowerLetter", "upperLetter", "russianLower", "russianUpper"):
        alphabet = "абвгдежзийклмнопрстуфхцчшщъыьэюя" if fmt.startswith("russian") else "abcdefghijklmnopqrstuvwxyz"
        if fmt in ("upperLetter", "russianUpper"):
            alphabet = alphabet.upper()
        if n > 0:
            return alphabet[(n - 1) % len(alphabet)] * ((n - 1) // len(alphabet) + 1)
    if fmt in ("lowerRoman", "upperRoman"):
        result = ""
        for value, digits in ((1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"),
                              (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"),
                              (5, "V"), (4, "IV"), (1, "I")):
            count, n = divmod(n, value)
            result += count * digits
        return result.lower() if fmt == "lowerRoman" else result
    return str(n).zfill(2) if fmt == "decimalZero" else str(n)


class _Numbering:
    """Счётчики независимы для каждого экземпляра списка, включая стили Word."""

    def __init__(self, doc):
        self.styles = {el.get(qn("w:styleId")): el for el in doc.styles.element.findall(qn("w:style"))}
        self.levels = {}
        self.counters = defaultdict(dict)
        for rel in doc.part.rels.values():
            if rel.reltype.endswith("/numbering") and not rel.is_external:
                root = parse_xml(rel.target_part.blob)
                definitions = {el.get(qn("w:abstractNumId")): el for el in root.findall(qn("w:abstractNum"))}
                for num in root.findall(qn("w:num")):
                    num_id = num.get(qn("w:numId"))
                    definition = definitions.get(_value(num, "abstractNumId"))
                    if definition is None:
                        continue
                    for lvl in definition.findall(qn("w:lvl")):
                        self.levels[num_id, int(lvl.get(qn("w:ilvl")))] = (lvl, None)
                    for override in num.findall(qn("w:lvlOverride")):
                        key = num_id, int(override.get(qn("w:ilvl")))
                        level = override.find(qn("w:lvl"))
                        if level is None:
                            level = self.levels.get(key, (None, None))[0]
                        self.levels[key] = (level, _value(override, "startOverride"))

    def prefix(self, paragraph):
        props = paragraph.find(qn("w:pPr"))
        style_id = _value(props, "pStyle")
        style = style_id
        seen = set()
        num_id = level = ""
        while True:
            num = props.find(qn("w:numPr")) if props is not None else None
            num_id = num_id or _value(num, "numId")
            level = level or _value(num, "ilvl")
            if style not in self.styles or style in seen:
                break
            seen.add(style)
            props = self.styles[style].find(qn("w:pPr"))
            style = _value(self.styles[style], "basedOn")
        if not num_id or num_id == "0":
            return "", None
        index = int(level) if level else next(
            (i for (key, i), (el, _) in self.levels.items()
             if key == num_id and style_id and _value(el, "pStyle") == style_id), 0
        )
        counters = self.counters[num_id]
        for i in list(counters):
            if i > index:
                el, _ = self.levels.get((num_id, i), (None, None))
                if int(_value(el, "lvlRestart", str(i))) > index:
                    counters.pop(i)
        for i in range(index + 1):
            el, start = self.levels.get((num_id, i), (None, None))
            if i not in counters:
                counters[i] = int(start or _value(el, "start", "1"))
            elif i == index:
                counters[i] += 1
        lvl, _ = self.levels.get((num_id, index), (None, None))
        fmt = _value(lvl, "numFmt")
        if fmt in ("bullet", "none"):
            return ("•" if fmt == "bullet" else ""), index

        def replace(m):
            i = int(m[1]) - 1
            el, _ = self.levels.get((num_id, i), (None, None))
            return _counter(counters[i], _value(el, "numFmt")) if i in counters else ""

        return re.sub(r"%([1-9])", replace, _value(lvl, "lvlText", f"%{index+1}.")), index


_NOTES = {"footnoteReference": ("footnotes", "Сноска"),
          "endnoteReference": ("endnotes", "Концевая сноска"),
          "commentReference": ("comments", "Комментарий")}


class _Reader:
    def __init__(self, doc):
        self.numbering = _Numbering(doc)
        self.notes = {}
        for rel in doc.part.rels.values():
            name = rel.reltype.rsplit("/", 1)[-1]
            if rel.is_external or name not in ("footnotes", "endnotes", "comments"):
                continue
            for note in parse_xml(rel.target_part.blob):
                if note.get(qn("w:type"), "normal") == "normal":
                    self.notes[name, note.get(qn("w:id"))] = note

    def _inline(self, node, comments):
        for child in node:
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "t":
                yield child.text or ""
            elif tag in ("tab", "br", "cr"):
                yield " " if tag == "tab" else "\n"
            elif tag == "noBreakHyphen":
                yield "-"
            elif tag in _NOTES:
                name, label = _NOTES[tag]
                key = name, child.get(qn("w:id"))
                note = self.notes.pop(key, None)
                if note is not None:
                    body = " ".join(block.text for block in self.blocks(note))
                    if name == "comments":
                        comments.append(Block(body, "comment"))
                    else:
                        yield f" [{label} {key[1]}. {body}]"
                    self.notes[key] = note
            elif tag not in ("del", "moveFrom", "pPr", "rPr", "instrText", "Fallback"):
                yield from self._inline(child, comments)

    def _table(self, table):
        headers = {}
        merged = {}
        for row_idx, row in enumerate(table.findall(qn("w:tr"))):
            col = int(_value(row.find(qn("w:trPr")), "gridBefore", "0"))
            fields = []
            for cell in row.findall(qn("w:tc")):
                props = cell.find(qn("w:tcPr"))
                width = int(_value(props, "gridSpan", "1"))
                value = " / ".join(block.text for block in self.blocks(cell) if block.kind != "comment")
                vertical = props.find(qn("w:vMerge")) if props is not None else None
                if vertical is not None and _value(props, "vMerge") != "restart":
                    value = value or merged.get(col, "")
                if vertical is not None:
                    merged[col] = value
                else:
                    merged.pop(col, None)
                if row_idx == 0:
                    for idx in range(col, col + width):
                        headers[idx] = value
                label = headers.get(col) if row_idx else ""
                fields.append(f"{label} = {value}" if label else value)
                col += width
            if any(fields):
                yield Block(" | ".join(fields), "table")

    def blocks(self, parent):
        for el in parent:
            if el.tag == qn("w:p"):
                prefix, level = self.numbering.prefix(el)
                comments = []
                text = "".join(self._inline(el, comments)).strip()
                if text or prefix:
                    yield Block(f"{prefix} {text}".strip(), "paragraph", level)
                yield from comments
            elif el.tag == qn("w:tbl"):
                yield from self._table(el)
            elif el.tag in (qn("w:sdt"), qn("w:sdtContent"), qn("w:ins"),
                            qn("w:moveTo"), qn("w:customXml")):
                yield from self.blocks(el)


def read_docx(data: bytes) -> list[Block]:
    doc = Document(BytesIO(data))
    blocks = list(_Reader(doc).blocks(doc.element.body))
    if not any(block.text.strip() for block in blocks):
        raise ValueError("нет доступного текста в документе")
    return blocks
