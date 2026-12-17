"""Render an EPUB to a rasterized PDF (page images, no selectable text).

Usage:
    python tests/roundtrip/epub_to_pdf.py input.epub -o output.pdf [--dpi 150]

Extracts XHTML chapters, renders them via PyMuPDF's Story API, rasterizes
each page at the given DPI, and assembles a PDF of page images — simulating
what a user would see on a desktop screen.
"""
from __future__ import annotations

import argparse
import base64
import os
import sys
import zipfile

import pymupdf
from lxml import etree

PAGE_W = 595  # A4 width in points
PAGE_H = 842  # A4 height in points
MARGIN = 50
DPI = 150


def _extract_epub(epub_path: str) -> tuple[list[tuple[str, bytes]], dict[str, bytes]]:
    """Return (chapters_xhtml, images) from an EPUB."""
    chapters: list[tuple[str, bytes]] = []
    images: dict[str, bytes] = {}

    with zipfile.ZipFile(epub_path) as z:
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

        manifest = {}
        for item in opf.xpath("//opf:manifest/opf:item", namespaces=opf_ns):
            manifest[item.get("id")] = item.get("href")

        spine_ids = [ref.get("idref") for ref in opf.xpath("//opf:spine/opf:itemref", namespaces=opf_ns)]

        for sid in spine_ids:
            href = manifest.get(sid, "")
            full = os.path.join(opf_dir, href) if opf_dir else href
            full = os.path.normpath(full)
            if full in z.namelist() and href.endswith((".xhtml", ".html")):
                chapters.append((href, z.read(full)))

        for n in z.namelist():
            if any(n.lower().endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".gif", ".svg")):
                images[os.path.basename(n)] = z.read(n)

    return chapters, images


def _xhtml_to_story_html(xhtml_bytes: bytes, images: dict[str, bytes]) -> str:
    """Convert EPUB XHTML to HTML with base64-inlined images for Story."""
    try:
        doc = etree.fromstring(xhtml_bytes)
    except etree.XMLSyntaxError:
        doc = etree.HTML(xhtml_bytes)

    body = doc.find(".//{http://www.w3.org/1999/xhtml}body")
    if body is None:
        body = doc.find(".//body")
    if body is None:
        return "<p>(empty page)</p>"

    def _strip_ns(el):
        if el.tag and "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
        for child in el:
            _strip_ns(child)
    _strip_ns(body)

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
            img.set("width", str(min(PAGE_W - 2 * MARGIN, 400)))

    return etree.tostring(body, encoding="unicode", method="html")


def epub_to_pdf(epub_path: str, pdf_path: str, dpi: int = DPI) -> int:
    """Render EPUB to a rasterized PDF. Returns page count."""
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

    content_rect = pymupdf.Rect(MARGIN, MARGIN, PAGE_W - MARGIN, PAGE_H - MARGIN)
    mediabox = pymupdf.Rect(0, 0, PAGE_W, PAGE_H)

    import tempfile

    # Step 1: render chapters into a temp vector PDF
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".pdf")
    os.close(tmp_fd)
    try:
        writer = pymupdf.DocumentWriter(tmp_path)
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
                if not more:
                    break
        writer.close()

        # Step 2: rasterize each page and build the output PDF from page images
        zoom = dpi / 72.0
        mat = pymupdf.Matrix(zoom, zoom)
        vec = pymupdf.open(tmp_path)
        out = pymupdf.open()

        for pno in range(len(vec)):
            pix = vec[pno].get_pixmap(matrix=mat, colorspace=pymupdf.csRGB)
            img_data = pix.tobytes("png")
            page = out.new_page(width=PAGE_W, height=PAGE_H)
            page.insert_image(pymupdf.Rect(0, 0, PAGE_W, PAGE_H), stream=img_data)

        out.save(pdf_path, deflate=True, garbage=4)
        total = len(out)
        out.close()
        vec.close()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
    return total


def main(argv=None):
    ap = argparse.ArgumentParser(description="Render EPUB to rasterized PDF")
    ap.add_argument("input", help="input EPUB file")
    ap.add_argument("-o", "--output", required=True, help="output PDF path")
    ap.add_argument("--dpi", type=int, default=DPI, help=f"render resolution (default: {DPI})")
    a = ap.parse_args(argv)

    n = epub_to_pdf(a.input, a.output, a.dpi)
    print(f"{a.input} -> {a.output} ({n} pages, {a.dpi} dpi)")


if __name__ == "__main__":
    main()
