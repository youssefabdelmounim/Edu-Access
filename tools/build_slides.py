"""Generate the PowerPoint version of the pedagogical support.

Usage::

    python tools/build_slides.py

Reads ``presentation/Support_pedagogique_EduAccess.md`` (slides separated by
``---``, titles with ``#``/``##``, bullets with ``*``/``-``) and writes
``presentation/EduAccess_Support_Cours.pptx``.
"""

from __future__ import annotations

import re
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

TITLE_COLOR = RGBColor(0x1F, 0x3A, 0x5F)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT_ROOT / "presentation" / "Support_pedagogique_EduAccess.md"
OUTPUT = PROJECT_ROOT / "presentation" / "EduAccess_Support_Cours.pptx"


def parse_slides(markdown: str) -> list[dict]:
    slides = []
    for chunk in re.split(r"\n---\s*\n", markdown):
        lines = [line.rstrip() for line in chunk.strip().splitlines()]
        title = None
        bullets: list[str] = []
        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith(">") or stripped.startswith("|---"):
                continue
            if stripped.startswith("#"):
                heading = stripped.lstrip("#").strip()
                if title is None:
                    title = heading
                    continue
                bullets.append(heading)
                continue
            if stripped.startswith(("*", "-")):
                bullets.append("• " + re.sub(r"\*\*(.+?)\*\*", r"\1",
                                             stripped[1:].strip()))
                continue
            if stripped.startswith("|"):
                cells = [c.strip() for c in stripped.strip("|").split("|")]
                bullets.append("   " + " | ".join(cells))
                continue
            if stripped.startswith("```"):
                continue
            bullets.append(re.sub(r"\*\*(.+?)\*\*", r"\1", stripped))
        if title:
            slides.append({"title": title, "bullets": bullets})
    return slides


def build() -> Path:
    slides = parse_slides(SOURCE.read_text(encoding="utf-8"))
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    for index, slide in enumerate(slides):
        canvas = prs.slides.add_slide(blank)

        title_box = canvas.shapes.add_textbox(
            Inches(0.6), Inches(0.35), Inches(12.1), Inches(1.0)
        )
        title_frame = title_box.text_frame
        title_frame.text = slide["title"]
        title_run = title_frame.paragraphs[0].runs[0]
        title_run.font.size = Pt(30 if index else 34)
        title_run.font.bold = True
        title_run.font.color.rgb = TITLE_COLOR

        body_box = canvas.shapes.add_textbox(
            Inches(0.6), Inches(1.45), Inches(12.1), Inches(5.6)
        )
        body = body_box.text_frame
        body.word_wrap = True
        for i, bullet in enumerate(slide["bullets"][:22]):
            paragraph = body.paragraphs[0] if i == 0 else body.add_paragraph()
            paragraph.text = bullet
            paragraph.level = 0 if bullet.startswith("•") else 1
            run = paragraph.runs[0]
            run.font.size = Pt(16 if bullet.startswith("•") else 14)
            paragraph.space_after = Pt(6)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT)
    print(f"{len(slides)} slides -> {OUTPUT}")
    return OUTPUT


if __name__ == "__main__":
    build()
