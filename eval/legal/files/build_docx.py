"""Build the fictional test documents (``dNN_*.docx``) from their Markdown sources in ``src/``.

The check tasks point at the ``.docx`` files, like the jury's ``files/`` folder. The Markdown
sources are what we edit and review. Arabic documents get right-to-left paragraphs.

Usage:
    uv run python eval/legal/files/build_docx.py
"""

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

HERE = Path(__file__).resolve().parent
_ARABIC = re.compile(r"[؀-ۿ]")


def _rtl(paragraph) -> None:
    paragraph.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    paragraph._p.get_or_add_pPr().append(OxmlElement("w:bidi"))
    for run in paragraph.runs:
        run._r.get_or_add_rPr().append(OxmlElement("w:rtl"))


def _add(doc, text: str, *, bold: bool = False, size: int = 11, rtl: bool = False) -> None:
    paragraph = doc.add_paragraph()
    run = paragraph.add_run(text)
    run.bold = bold
    run.font.size = Pt(size)
    if rtl:
        run.font.name = "Arial"
        run._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:cs"), "Arial")
        _rtl(paragraph)


def build(source: Path) -> Path:
    text = source.read_text(encoding="utf-8")
    rtl = bool(_ARABIC.search(text))
    doc = Document()
    for block in text.split("\n\n"):
        line = " ".join(block.split())
        if not line:
            continue
        if line.startswith("# "):
            _add(doc, line[2:], bold=True, size=14, rtl=rtl)
        elif line.startswith("## "):
            _add(doc, line[3:], bold=True, rtl=rtl)
        else:
            _add(doc, line, rtl=rtl)
    out = HERE / f"{source.stem}.docx"
    doc.core_properties.author = ""
    doc.save(out)
    return out


def main() -> int:
    sources = sorted((HERE / "src").glob("d*.md"))
    for source in sources:
        print(build(source).relative_to(HERE.parent))
    return 0 if sources else 1


if __name__ == "__main__":
    sys.exit(main())
