"""Render an EPUB to a PDF by rasterizing each page at desktop resolution.

Usage:
    python tests/roundtrip/epub_to_pdf.py input.epub -o output.pdf [--width 800] [--dpi 150]

Extracts XHTML chapters, renders them to page images using PyMuPDF's Story API,
and assembles a multi-page PDF with real selectable text and embedded images.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import zipfile

import pymupdf
from lxml import etree

NS = {"x": "http://www.w3.org/1999/xhtml"}

# A4-ish at 72 dpi
PAGE_W = 595  # ~210mm
PAGE_H = 842  # ~297mm
MARGIN = 50


def _extract_epub(epub_path: str) -> tuple[list[tuple[str, bytes]], dict[str, bytes]]:
    """Return (chapters_xhtml, images) from an EPUB."""
    chapters: list[tuple[str, bytes]] = []
    images: dict[str, bytes] = {}

    with zipfile.ZipFile(epub_path) as z:
        # find spine order from content.opf
        opf_path = None
        for n in z.namelist():
            if n.endswith(".opf"):
                opf_path = n
                break
        if not opf_path:
            raise ValueError("No .opf file found in EPUB")

        opf = etree.fromstring(z.read(opf_path))
        opf_ns = {"opf": "http://www.idpf.org/2007/opf"}
        opf_dir = os.path.dirname(opf_path)

        # build manifest id -> href map
        manifest = {}
        for item in opf.xpath("//opf:manifest/opf:item", namespaces=opf_ns):
            manifest[item.get("id")] = item.get("href")

        # spine order
        spine_ids = [ref.get("idref") for ref in opf.xpath("//opf:spine/opf:itemref", namespaces=opf_ns)]

        for sid in spine_ids:
            href = manifest.get(sid, "")
            full = os.path.join(opf_dir, href) if opf_dir else href
            full = os.path.normpath(full)
            if full in z.namelist() and href.endswith((".xhtml", ".html")):
                chapters.append((href, z.read(full)))

        # collect images
        for n in z.namelist():
            if any(n.lower().endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".gif", ".svg")):
                images[os.path.basename(n)] = z.read(n)

    return chapters, images


def _xhtml_to_story_html(xhtml_bytes: bytes, images: dict[str, bytes]) -> str:
    """Convert EPUB XHTML to simplified HTML suitable for pymupdf.Story.

    Inlines images as base64 data URIs, strips namespaces, and simplifies structure.
    """
    import base64

    try:
        doc = etree.fromstring(xhtml_bytes)
    except etree.XMLSyntaxError:
        doc = etree.HTML(xhtml_bytes)

    # extract body content
    body = doc.find(".//{http://www.w3.org/1999/xhtml}body")
    if body is None:
        body = doc.find(".//body")
    if body is None:
        return "<p>(empty page)</p>"

    def _strip_ns(el):
        """Remove namespace prefixes from tags."""
        if el.tag and "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
        for child in el:
            _strip_ns(child)

    _strip_ns(body)

    # inline images as base64
    for img in body.iter("img"):
        src = img.get("src", "")
        basename = os.path.basename(src)
        if basename in images:
            data = images[basename]
            ext = os.path.splitext(basename)[1].lstrip(".")
            if ext == "jpg":
                ext = "jpeg"
            b64 = base64.b64encode(data).decode()
            img.set("src", f"data:image/{ext};base64,{b64}")
            # set a reasonable width
            img.set("width", str(min(PAGE_W - 2 * MARGIN, 400)))

    html = etree.tostring(body, encoding="unicode", method="html")
    return html


def _render_chapter_pages(html: str, page_w: float, page_h: float, margin: float) -> list[pymupdf.Pixmap]:
    """Render HTML content to a list of page pixmaps using pymupdf.Story."""
    css = f"""
    body {{ font-family: serif; font-size: 11pt; line-height: 1.5; }}
    h1 {{ font-size: 18pt; font-weight: bold; margin-top: 12pt; margin-bottom: 8pt; }}
    h2 {{ font-size: 15pt; font-weight: bold; margin-top: 10pt; margin-bottom: 6pt; }}
    h3 {{ font-size: 13pt; font-weight: bold; margin-top: 8pt; margin-bottom: 4pt; }}
    p {{ margin-top: 4pt; margin-bottom: 4pt; }}
    img {{ margin-top: 8pt; margin-bottom: 8pt; }}
    figcaption {{ font-size: 9pt; font-style: italic; }}
    table {{ border-collapse: collapse; margin-top: 8pt; margin-bottom: 8pt; }}
    th, td {{ border: 0.5pt solid #666; padding: 3pt 6pt; font-size: 10pt; }}
    th {{ background-color: #eee; font-weight: bold; }}
    """

    story = pymupdf.Story(html=html, user_css=css)
    pages = []

    content_rect = pymupdf.Rect(margin, margin, page_w - margin, page_h - margin)
    mediabox = pymupdf.Rect(0, 0, page_w, page_h)

    writer = pymupdf.DocumentWriter(pymupdf.open(), 0)

    while True:
        dev = writer.begin_page(mediabox)
        more, filled = story.place(content_rect)
        story.draw(dev)
        writer.end_page()
        pages.append(True)  # placeholder
        if not more:
            break

    # Instead of pixmaps, write directly to a document
    return len(pages)


def epub_to_pdf(epub_path: str, pdf_path: str, page_w: float = PAGE_W, page_h: float = PAGE_H,
                margin: float = MARGIN) -> int:
    """Convert an EPUB to PDF. Returns the number of pages."""
    chapters, images = _extract_epub(epub_path)

    css = """
    body { font-family: serif; font-size: 11pt; line-height: 1.5; }
    h1 { font-size: 18pt; font-weight: bold; margin-top: 14pt; margin-bottom: 8pt; }
    h2 { font-size: 15pt; font-weight: bold; margin-top: 12pt; margin-bottom: 6pt; }
    h3 { font-size: 13pt; font-weight: bold; margin-top: 10pt; margin-bottom: 4pt; }
    p { margin-top: 4pt; margin-bottom: 4pt; }
    img { margin-top: 8pt; margin-bottom: 8pt; }
    figcaption { font-size: 9pt; font-style: italic; text-align: center; }
    figure { text-align: center; margin-top: 8pt; margin-bottom: 8pt; }
    table { border-collapse: collapse; margin-top: 8pt; margin-bottom: 8pt; }
    th, td { border: 0.5pt solid #666; padding: 3pt 6pt; font-size: 10pt; }
    th { background-color: #eee; font-weight: bold; }
    """

    content_rect = pymupdf.Rect(margin, margin, page_w - margin, page_h - margin)
    mediabox = pymupdf.Rect(0, 0, page_w, page_h)

    writer = pymupdf.DocumentWriter(pdf_path)
    total_pages = 0

    for _, xhtml_bytes in chapters:
        html = _xhtml_to_story_html(xhtml_bytes, images)
        try:
            story = pymupdf.Story(html=html, user_css=css)
        except Exception as e:
            print(f"  Warning: Story creation failed: {e}", file=sys.stderr)
            continue

        while True:
            dev = writer.begin_page(mediabox)
            more, _ = story.place(content_rect)
            story.draw(dev)
            writer.end_page()
            total_pages += 1
            if not more:
                break

    writer.close()
    return total_pages


def main(argv=None):
    ap = argparse.ArgumentParser(description="Render EPUB to PDF by rasterizing pages")
    ap.add_argument("input", help="input EPUB file")
    ap.add_argument("-o", "--output", required=True, help="output PDF path")
    ap.add_argument("--width", type=float, default=PAGE_W, help=f"page width in points (default: {PAGE_W})")
    ap.add_argument("--height", type=float, default=PAGE_H, help=f"page height in points (default: {PAGE_H})")
    ap.add_argument("--margin", type=float, default=MARGIN, help=f"page margin in points (default: {MARGIN})")
    a = ap.parse_args(argv)

    n = epub_to_pdf(a.input, a.output, a.width, a.height, a.margin)
    print(f"{a.input} -> {a.output} ({n} pages)")


if __name__ == "__main__":
    main()
