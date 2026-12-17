"""Run the full round-trip test: generate EPUB -> PDF -> EPUB -> compare.

Usage:
    python tests/roundtrip/run.py [--preset diagrams] [--ocr-mode auto|text] [--keep]
    python tests/roundtrip/run.py --epub existing.epub [--ocr-mode text] [--keep]

Steps:
    1. Generate (or use) a source EPUB with known content
    2. Render EPUB to PDF via rasterization
    3. Convert PDF back to EPUB using pdf2epub
    4. Compare reconverted EPUB against the original
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from generate_epub import PRESETS, write_epub
from epub_to_pdf import epub_to_pdf
from compare import compare, print_report


def run(preset: str = "diagrams", epub_path: str | None = None,
        ocr_mode: str = "auto", keep: bool = False, output_dir: str | None = None,
        ml: bool = False) -> bool:
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        tmpdir = output_dir
    elif keep:
        tmpdir = tempfile.mkdtemp(prefix="roundtrip_")
    else:
        tmpdir = tempfile.mkdtemp(prefix="roundtrip_")

    orig_epub = os.path.join(tmpdir, "original.epub")
    pdf_path = os.path.join(tmpdir, "rendered.pdf")
    reconv_epub = os.path.join(tmpdir, "reconverted.epub")

    # Step 1: Generate or copy source EPUB
    if epub_path:
        import shutil
        shutil.copy2(epub_path, orig_epub)
        print(f"[1/4] Using existing EPUB: {epub_path}")
    else:
        print(f"[1/4] Generating EPUB (preset={preset})...")
        content = PRESETS[preset]()
        write_epub(content, orig_epub)
        print(f"       -> {orig_epub}")

    # Step 2: EPUB -> PDF
    print(f"[2/4] Rendering EPUB to PDF...")
    n_pages = epub_to_pdf(orig_epub, pdf_path)
    print(f"       -> {pdf_path} ({n_pages} pages)")

    # Step 3: PDF -> EPUB via pdf2epub
    print(f"[3/4] Converting PDF to EPUB (ocr={ocr_mode}, ml={'on' if ml or ocr_mode == 'text' else 'off'})...")
    from pdf2epub.converter import ConversionOptions, convert
    opts = ConversionOptions(
        ocr=ocr_mode,
        ml="on" if (ml or ocr_mode == "text") else "off",
    )
    rep = convert(pdf_path, reconv_epub, opts)
    print(f"       -> {reconv_epub}")
    print(f"       {rep.pages} pages, {rep.headings} headings, {rep.tables} tables, "
          f"{rep.images} images ({rep.equations} equations), lang={rep.language}")

    # Step 4: Compare
    print(f"[4/4] Comparing...")
    result = compare(orig_epub, reconv_epub)
    print_report(result, orig_epub, reconv_epub)

    if keep or output_dir:
        print(f"Files kept in: {tmpdir}")
    else:
        # clean up
        for f in [orig_epub, pdf_path, reconv_epub]:
            if os.path.exists(f):
                os.unlink(f)
        os.rmdir(tmpdir)

    ok = result.text_recall >= 0.7
    print(f"{'PASS' if ok else 'FAIL'}: text_recall={result.text_recall:.4f}")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run round-trip EPUB -> PDF -> EPUB test")
    ap.add_argument("--preset", default="diagrams", choices=list(PRESETS.keys()),
                    help="content preset for EPUB generation")
    ap.add_argument("--epub", help="use an existing EPUB instead of generating one")
    ap.add_argument("--ocr-mode", default="auto", choices=["auto", "off", "force", "text"],
                    help="OCR mode for pdf2epub conversion")
    ap.add_argument("--ml", action="store_true", help="enable ML layout model")
    ap.add_argument("--keep", action="store_true", help="keep intermediate files")
    ap.add_argument("-o", "--output-dir", help="output directory for intermediate files")
    a = ap.parse_args(argv)

    ok = run(preset=a.preset, epub_path=a.epub, ocr_mode=a.ocr_mode,
             keep=a.keep, output_dir=a.output_dir, ml=a.ml)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
