"""Benchmark pdf2epub against other PDF-to-EPUB converters.

Usage:
    python tests/benchmark.py                        # all tools, all docs
    python tests/benchmark.py --tools pdf2epub calibre  # specific tools
    python tests/benchmark.py --summary-only         # print from cached results
    python tests/benchmark.py --summary-only --markdown  # Markdown table

Metrics:
    recall     — fraction of PDF text-layer words found in EPUB (word overlap)
    precision  — fraction of EPUB words that come from the PDF text layer
    valid      — passes EPUBCheck 5.x
    headings   — count of h1-h6 elements
    tables     — count of <table> elements
    images     — count of <img> elements
    frag_pct   — % of paragraphs that are short non-terminal fragments

Note on recall: the PDF text layer includes running headers, footers, page
numbers, and print-production metadata. Tools that strip these (like pdf2epub)
get lower recall but higher precision. A recall gap does not necessarily mean
missing content—it often means less noise.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter

from lxml import etree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

CORPUS = os.path.join(HERE, "corpus")
NS = {"x": "http://www.w3.org/1999/xhtml"}

_LIGATURES = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"})
_HYPHEN_EOL = re.compile(r"(\w)-\s*\n\s*(\w)")


def toks(s: str) -> Counter:
    s = _HYPHEN_EOL.sub(r"\1\2", s)
    return Counter(re.findall(r"[^\W_]+", s.lower().translate(_LIGATURES).replace("-", "")))


def pdf_ref_tokens(pdf: str) -> Counter:
    import pymupdf
    return toks(" ".join(p.get_text() for p in pymupdf.open(pdf)))


def evaluate_epub(epub_path: str, ref: Counter) -> dict:
    """Evaluate an EPUB using the same metrics as run_corpus.py."""
    from epub_check import check

    try:
        z = zipfile.ZipFile(epub_path)
    except Exception as e:
        return {"error": str(e)}

    paras, body = [], []
    headings = 0
    chapters = 0
    tables = 0
    images = 0
    lists = 0
    footnotes = 0
    has_toc = False
    has_page_list = False
    has_cover = False
    has_metadata = {}

    # Check OPF for metadata
    opf_names = [n for n in z.namelist() if n.endswith(".opf")]
    if opf_names:
        try:
            opf = z.read(opf_names[0]).decode()
            has_metadata["title"] = bool(re.search(r"<dc:title>[^<]+</dc:title>", opf))
            has_metadata["author"] = bool(re.search(r"<dc:creator>[^<]+</dc:creator>", opf))
            has_metadata["language"] = bool(re.search(r"<dc:language>[^<]+</dc:language>", opf))
            has_metadata["date"] = bool(re.search(r"<dc:date>", opf))
            has_metadata["description"] = bool(re.search(r"<dc:description>", opf))
            has_metadata["accessibility"] = bool(re.search(r"schema:accessibilityFeature", opf))
            has_metadata["page_numbers"] = bool(re.search(r"printPageNumbers", opf))
        except Exception:
            pass

    # Check nav for TOC and page-list
    nav_names = [n for n in z.namelist() if "nav" in n.lower() and n.endswith(".xhtml")]
    for nav_name in nav_names:
        try:
            nav = z.read(nav_name).decode()
            if 'epub:type="toc"' in nav or "type='toc'" in nav:
                has_toc = True
            if "page-list" in nav:
                has_page_list = True
        except Exception:
            pass

    has_cover = any("cover" in n.lower() for n in z.namelist() if n.endswith((".xhtml", ".jpg", ".png")))

    # Count structural elements in chapter files
    chap_files = sorted(n for n in z.namelist()
                        if n.endswith((".xhtml", ".html"))
                        and not any(x in n.lower() for x in ("nav.", "toc.", "cover", "title")))

    chapters = len(chap_files)

    for n in chap_files:
        try:
            raw = z.read(n)
            # Try to parse as XML first, fall back to permissive HTML parsing
            try:
                doc = etree.fromstring(raw)
            except Exception:
                parser = etree.HTMLParser()
                doc = etree.fromstring(raw, parser)

            body.append(" ".join(doc.xpath("//x:body//text()", namespaces=NS)))
            # Also try without namespace for Calibre/Pandoc output
            body.append(" ".join(doc.xpath("//body//text()")))

            for tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
                headings += len(doc.xpath(f"//x:{tag}", namespaces=NS))
                headings += len(doc.xpath(f"//{tag}"))

            tables += len(doc.xpath("//x:table", namespaces=NS))
            tables += len(doc.xpath("//table"))

            images += len(doc.xpath("//x:img", namespaces=NS))
            images += len(doc.xpath("//img"))

            lists += len(doc.xpath("//x:ul|//x:ol", namespaces=NS))
            lists += len(doc.xpath("//ul|//ol"))

            footnotes += len(doc.xpath("//*[@class='footnote']", namespaces=NS))
            footnotes += len(doc.xpath("//*[@class='footnote']"))

            for p in doc.xpath("//x:p|//x:li|//x:dd|//x:dt", namespaces=NS):
                tag = p.tag.rsplit("}", 1)[-1]
                is_li = tag in ("li", "dt", "dd")
                nsubs = len(p.xpath(".//x:sub|.//x:sup[not(parent::x:a[contains(@*[local-name()='type'],'noteref')])]", namespaces=NS))
                paras.append(("".join(p.itertext()).strip(), nsubs, is_li))
            for p in doc.xpath("//p|//li|//dd|//dt"):
                txt = "".join(p.itertext()).strip()
                if txt:
                    tag = p.tag.rsplit("}", 1)[-1] if "}" in p.tag else p.tag
                    is_li = tag in ("li", "dt", "dd")
                    paras.append((txt, len(p.xpath(".//sub|.//sup")), is_li))
        except Exception:
            continue

    got = toks(" ".join(body))
    common = sum((ref & got).values())
    texts = [t for t, _, _ in paras if t]
    frag = sum(1 for t, _, li in paras if t and not li and len(t) < 40
               and not t.endswith((".", "?", "!", ":", '"', "”", "]", ")",
                                        "。", "？", "！")))
    dup = sum(1 for a, b in zip(texts, texts[1:]) if a == b and len(a) >= 60)
    mathjunk = sum(1 for t, s, _ in paras if s >= 3 and len(t) < 120 and len(t) / s < 15)

    valid_errors = check(epub_path)

    file_size = os.path.getsize(epub_path)

    return {
        "recall": round(common / max(sum(ref.values()), 1), 4),
        "precision": round(common / max(sum(got.values()), 1), 4),
        "valid": valid_errors == [],
        "valid_errors": len(valid_errors),
        "chapters": chapters,
        "headings": headings,
        "tables": tables,
        "images": images,
        "lists": lists,
        "footnotes": footnotes,
        "paras": len(texts),
        "frag_pct": round(100 * frag / max(len(texts), 1), 1),
        "mathjunk": mathjunk,
        "dup": dup,
        "has_toc": has_toc,
        "has_page_list": has_page_list,
        "has_cover": has_cover,
        "metadata": has_metadata,
        "file_size_kb": round(file_size / 1024, 1),
    }


def run_pdf2epub(pdf: str, out: str) -> float:
    from pdf2epub import ConversionOptions, convert
    t0 = time.time()
    convert(pdf, out, ConversionOptions())
    return time.time() - t0


def run_calibre(pdf: str, out: str) -> float:
    t0 = time.time()
    subprocess.run(["ebook-convert", pdf, out], capture_output=True, timeout=300)
    return time.time() - t0


def run_docling(pdf: str, out: str) -> float:
    """Convert PDF via Docling (HTML output wrapped in minimal EPUB)."""
    from docling.document_converter import DocumentConverter
    t0 = time.time()
    converter = DocumentConverter()
    result = converter.convert(pdf)
    html = result.document.export_to_html()
    tmpdir = tempfile.mkdtemp()
    _wrap_html_as_epub(html, out, tmpdir)
    return time.time() - t0


def _wrap_html_as_epub(html: str, epub_path: str, tmpdir: str) -> None:
    """Wrap raw HTML into a minimal EPUB 3 container."""
    import uuid
    uid = str(uuid.uuid4())
    os.makedirs(os.path.join(tmpdir, "META-INF"), exist_ok=True)
    os.makedirs(os.path.join(tmpdir, "OEBPS"), exist_ok=True)

    with open(os.path.join(tmpdir, "mimetype"), "w") as f:
        f.write("application/epub+zip")

    with open(os.path.join(tmpdir, "META-INF", "container.xml"), "w") as f:
        f.write('<?xml version="1.0"?>\n'
                '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">\n'
                '  <rootfiles><rootfile full-path="OEBPS/content.opf" '
                'media-type="application/oebps-package+xml"/></rootfiles>\n'
                '</container>')

    xhtml = (f'<?xml version="1.0" encoding="utf-8"?>\n'
             f'<html xmlns="http://www.w3.org/1999/xhtml">\n'
             f'<head><title>Docling conversion</title></head>\n'
             f'<body>\n{html}\n</body></html>')
    with open(os.path.join(tmpdir, "OEBPS", "chapter.xhtml"), "w") as f:
        f.write(xhtml)

    opf = (f'<?xml version="1.0" encoding="utf-8"?>\n'
           f'<package xmlns="http://www.idpf.org/2007/opf" unique-identifier="uid" version="3.0">\n'
           f'  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
           f'    <dc:identifier id="uid">{uid}</dc:identifier>\n'
           f'    <dc:title>Docling conversion</dc:title>\n'
           f'    <dc:language>en</dc:language>\n'
           f'    <meta property="dcterms:modified">2024-01-01T00:00:00Z</meta>\n'
           f'  </metadata>\n'
           f'  <manifest>\n'
           f'    <item id="ch" href="chapter.xhtml" media-type="application/xhtml+xml"/>\n'
           f'    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>\n'
           f'  </manifest>\n'
           f'  <spine><itemref idref="ch"/></spine>\n'
           f'</package>')
    with open(os.path.join(tmpdir, "OEBPS", "content.opf"), "w") as f:
        f.write(opf)

    nav = ('<?xml version="1.0" encoding="utf-8"?>\n'
           '<html xmlns="http://www.w3.org/1999/xhtml" '
           'xmlns:epub="http://www.idpf.org/2007/ops">\n'
           '<head><title>Navigation</title></head><body>\n'
           '<nav epub:type="toc"><ol><li><a href="chapter.xhtml">Content</a></li></ol></nav>\n'
           '</body></html>')
    with open(os.path.join(tmpdir, "OEBPS", "nav.xhtml"), "w") as f:
        f.write(nav)

    with zipfile.ZipFile(epub_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        for root, _dirs, files in os.walk(tmpdir):
            for fn in files:
                fp = os.path.join(root, fn)
                arcname = os.path.relpath(fp, tmpdir)
                if arcname == "mimetype":
                    continue
                zf.write(fp, arcname)


def run_pymupdf4llm(pdf: str, out: str) -> float:
    """Convert PDF via pymupdf4llm (Markdown output wrapped in EPUB)."""
    import pymupdf4llm
    t0 = time.time()
    md = pymupdf4llm.to_markdown(pdf)
    html = _md_to_html(md)
    tmpdir = tempfile.mkdtemp()
    _wrap_html_as_epub(html, out, tmpdir)
    return time.time() - t0


def _md_to_html(md: str) -> str:
    """Convert Markdown to HTML using simple regex transforms."""
    import html as html_mod
    lines = md.split("\n")
    out_lines = []
    for line in lines:
        if line.startswith("# "):
            out_lines.append(f"<h1>{html_mod.escape(line[2:])}</h1>")
        elif line.startswith("## "):
            out_lines.append(f"<h2>{html_mod.escape(line[3:])}</h2>")
        elif line.startswith("### "):
            out_lines.append(f"<h3>{html_mod.escape(line[4:])}</h3>")
        elif line.startswith("#### "):
            out_lines.append(f"<h4>{html_mod.escape(line[5:])}</h4>")
        elif line.strip() == "":
            out_lines.append("")
        elif line.startswith("!["):
            out_lines.append("")
        else:
            out_lines.append(f"<p>{html_mod.escape(line)}</p>")
    return "\n".join(out_lines)


TOOLS = {
    "pdf2epub": run_pdf2epub,
    "calibre": run_calibre,
    "docling": run_docling,
    "pymupdf4llm": run_pymupdf4llm,
}


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark pdf2epub against other PDF converters")
    ap.add_argument("names", nargs="*", help="corpus names to benchmark (default: all)")
    ap.add_argument("--tools", nargs="*", default=list(TOOLS.keys()),
                    help="tools to benchmark (default: all)")
    ap.add_argument("--output", default=os.path.join(HERE, "benchmark_results.json"),
                    help="output JSON path")
    ap.add_argument("--summary-only", action="store_true",
                    help="print summary from existing results without re-running")
    ap.add_argument("--markdown", action="store_true",
                    help="output summary as Markdown table")
    a = ap.parse_args()

    if a.summary_only:
        if not os.path.exists(a.output):
            print(f"No results file at {a.output}", file=sys.stderr)
            return 1
        with open(a.output) as f:
            results = json.load(f)
        dirs = sorted(results.keys())
        return _print_summary(results, dirs, markdown=a.markdown)

    # Check tool availability
    available_tools = {}
    for t in a.tools:
        if t == "pdf2epub":
            available_tools[t] = TOOLS[t]
        elif t == "calibre" and shutil.which("ebook-convert"):
            available_tools[t] = TOOLS[t]
        elif t == "pandoc" and shutil.which("pandoc"):
            available_tools[t] = TOOLS[t]
        elif t == "docling":
            try:
                import importlib
                importlib.import_module("docling.document_converter")
                available_tools[t] = TOOLS[t]
            except ImportError:
                print(f"  {t}: not installed, skipping", file=sys.stderr)
        elif t == "pymupdf4llm":
            try:
                import importlib
                importlib.import_module("pymupdf4llm")
                available_tools[t] = TOOLS[t]
            except ImportError:
                print(f"  {t}: not installed, skipping", file=sys.stderr)
        else:
            print(f"  {t}: not found, skipping", file=sys.stderr)

    if not available_tools:
        print("No tools available", file=sys.stderr)
        return 1

    dirs = sorted(d for d in os.listdir(CORPUS) if os.path.isdir(os.path.join(CORPUS, d)))
    if a.names:
        dirs = [d for d in dirs if d in a.names]

    # Load existing results to merge with (supports incremental tool runs)
    results = {}
    if os.path.exists(a.output):
        try:
            with open(a.output) as f:
                results = json.load(f)
        except (json.JSONDecodeError, IOError):
            pass

    for name in dirs:
        pdfs = [f for f in os.listdir(os.path.join(CORPUS, name)) if f.endswith(".pdf")]
        if not pdfs:
            continue
        pdf = os.path.join(CORPUS, name, pdfs[0])
        print(f"\n{'='*60}")
        print(f"  {name}")
        print(f"{'='*60}")

        ref = pdf_ref_tokens(pdf)
        if name not in results:
            results[name] = {}

        for tool_name, tool_fn in available_tools.items():
            tmpdir = tempfile.mkdtemp()
            out = os.path.join(tmpdir, f"{name}.epub")
            print(f"  {tool_name:12s} ... ", end="", flush=True)

            try:
                secs = tool_fn(pdf, out)
                if os.path.exists(out):
                    metrics = evaluate_epub(out, ref)
                    metrics["secs"] = round(secs, 1)
                    results[name][tool_name] = metrics
                    v = "✓" if metrics["valid"] else "✗"
                    print(f"{secs:5.1f}s  recall={metrics['recall']:.4f}  "
                          f"precision={metrics['precision']:.4f}  "
                          f"valid={v}  headings={metrics['headings']}  "
                          f"tables={metrics['tables']}  images={metrics['images']}  "
                          f"frag={metrics['frag_pct']}%")
                else:
                    results[name][tool_name] = {"error": "no output file produced"}
                    print("FAILED (no output)")
            except Exception as e:
                results[name][tool_name] = {"error": str(e)}
                print(f"FAILED ({e})")

    # Save results
    with open(a.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {a.output}")

    return _print_summary(results, sorted(results.keys()), markdown=a.markdown)


def _print_summary(results: dict, dirs: list[str], *, markdown: bool = False) -> int:
    all_tools_in_results: set[str] = set()
    for doc_data in results.values():
        all_tools_in_results.update(doc_data.keys())
    tool_names = sorted(all_tools_in_results, key=lambda t: (t != "pdf2epub", t))

    agg: dict[str, dict] = {t: {"recall": [], "precision": [], "f1": [], "valid": 0,
        "total": 0, "headings": 0, "tables": 0, "images": 0, "frag": [], "secs": [],
        "toc": 0, "page_list": 0, "metadata_fields": []} for t in tool_names}

    for name in dirs:
        for t in tool_names:
            m = results.get(name, {}).get(t, {})
            if "error" in m or "recall" not in m:
                continue
            agg[t]["recall"].append(m["recall"])
            agg[t]["precision"].append(m["precision"])
            agg[t]["f1"].append(_f1(m["recall"], m["precision"]))
            agg[t]["valid"] += 1 if m.get("valid") else 0
            agg[t]["total"] += 1
            agg[t]["headings"] += m.get("headings", 0)
            agg[t]["tables"] += m.get("tables", 0)
            agg[t]["images"] += m.get("images", 0)
            agg[t]["frag"].append(m.get("frag_pct", 0))
            agg[t]["secs"].append(m.get("secs", 0))
            agg[t]["toc"] += 1 if m.get("has_toc") else 0
            agg[t]["page_list"] += 1 if m.get("has_page_list") else 0
            meta = m.get("metadata", {})
            agg[t]["metadata_fields"].append(sum(1 for v in meta.values() if v))

    if markdown:
        return _print_markdown(agg, tool_names, results, dirs)

    # Plain-text summary
    print(f"\n{'='*120}")
    print("SUMMARY")
    print(f"{'='*120}")

    header = f"{'doc':15s}"
    for t in tool_names:
        header += f" | {'recall':>8s} {'prec':>8s} {'valid':>5s} {'heads':>5s} {'tbls':>5s} {'imgs':>5s} {'frag%':>5s} {'secs':>5s}"
    print(header)
    print("-" * len(header))

    for name in dirs:
        row = f"{name:15s}"
        for t in tool_names:
            m = results.get(name, {}).get(t, {})
            if "error" in m or "recall" not in m:
                row += f" | {'---':>8s} {'':>8s} {'':>5s} {'':>5s} {'':>5s} {'':>5s} {'':>5s} {'':>5s}"
                continue
            v = "✓" if m.get("valid") else "✗"
            row += (f" | {m['recall']:8.4f} {m['precision']:8.4f} "
                    f"{v:>5s} {m.get('headings',0):5d} {m.get('tables',0):5d} "
                    f"{m.get('images',0):5d} {m.get('frag_pct',0):5.1f} {m.get('secs',0):5.1f}")
        print(row)

    print("-" * len(header))
    avg_row = f"{'AVERAGE':15s}"
    for t in tool_names:
        a_ = agg[t]
        n = max(len(a_["recall"]), 1)
        vstr = f"{a_['valid']}/{a_['total']}"
        avg_row += (f" | {sum(a_['recall'])/n:8.4f} {sum(a_['precision'])/n:8.4f} "
                    f"{vstr:>5s} {a_['headings']:5d} {a_['tables']:5d} "
                    f"{a_['images']:5d} {sum(a_['frag'])/n:5.1f} {sum(a_['secs'])/n:5.1f}")
    print(avg_row)

    _print_feature_table(agg, tool_names)
    return 0


def _avg(lst: list) -> float:
    return sum(lst) / max(len(lst), 1)


def _f1(r: float, p: float) -> float:
    return 2 * r * p / max(r + p, 0.001)


def _print_feature_table(agg: dict, tool_names: list[str]) -> None:
    print(f"\n{'='*80}")
    print("FEATURE COMPARISON")
    print(f"{'='*80}")
    feat_header = f"{'Feature':35s}"
    for t in tool_names:
        feat_header += f" | {t:>12s}"
    print(feat_header)
    print("-" * len(feat_header))
    features = [
        ("Avg Recall (text accuracy)", lambda t: f"{_avg(agg[t]['recall']):.4f}"),
        ("Avg Precision", lambda t: f"{_avg(agg[t]['precision']):.4f}"),
        ("Avg F1 Score", lambda t: f"{_avg(agg[t]['f1']):.4f}"),
        ("Valid EPUBs", lambda t: f"{agg[t]['valid']}/{agg[t]['total']}"),
        ("Total Headings detected", lambda t: str(agg[t]["headings"])),
        ("Total Tables detected", lambda t: str(agg[t]["tables"])),
        ("Total Images extracted", lambda t: str(agg[t]["images"])),
        ("Avg Fragment %", lambda t: f"{_avg(agg[t]['frag']):.1f}%"),
        ("Avg Time (seconds)", lambda t: f"{_avg(agg[t]['secs']):.1f}"),
        ("TOC Navigation", lambda t: f"{agg[t]['toc']}/{agg[t]['total']}"),
        ("Page-list Navigation", lambda t: f"{agg[t]['page_list']}/{agg[t]['total']}"),
        ("Avg Metadata Fields", lambda t: f"{_avg(agg[t]['metadata_fields']):.1f}/7"),
    ]
    for feat_name, feat_fn in features:
        row = f"{feat_name:35s}"
        for t in tool_names:
            row += f" | {feat_fn(t):>12s}"
        print(row)


def _print_markdown(agg: dict, tool_names: list[str], results: dict, dirs: list[str]) -> int:
    n_docs = max(agg[tool_names[0]]["total"], 1) if tool_names else 0
    print(f"## Benchmark Results ({n_docs} documents)\n")
    print("| Metric |", " | ".join(f"**{t}**" for t in tool_names), "|")
    print("|---|" + "|".join("---:" for _ in tool_names) + "|")
    rows = [
        ("Avg Recall", lambda t: f"{_avg(agg[t]['recall']):.3f}"),
        ("Avg Precision", lambda t: f"{_avg(agg[t]['precision']):.3f}"),
        ("**Avg F1 Score**", lambda t: f"**{_avg(agg[t]['f1']):.3f}**"),
        ("Valid EPUBs", lambda t: f"{agg[t]['valid']}/{agg[t]['total']}"),
        ("Headings detected", lambda t: str(agg[t]["headings"])),
        ("Tables detected", lambda t: str(agg[t]["tables"])),
        ("Images extracted", lambda t: str(agg[t]["images"])),
        ("Avg Fragmentation", lambda t: f"{_avg(agg[t]['frag']):.1f}%"),
        ("Avg Speed (sec)", lambda t: f"{_avg(agg[t]['secs']):.1f}"),
        ("TOC Navigation", lambda t: f"{agg[t]['toc']}/{agg[t]['total']}"),
        ("Page-list Nav", lambda t: f"{agg[t]['page_list']}/{agg[t]['total']}"),
        ("Metadata (of 7)", lambda t: f"{_avg(agg[t]['metadata_fields']):.1f}"),
    ]
    for label, fn in rows:
        vals = " | ".join(fn(t) for t in tool_names)
        print(f"| {label} | {vals} |")

    # Per-doc recall table
    print(f"\n### Per-document recall\n")
    print("| Document |", " | ".join(tool_names), "|")
    print("|---|" + "|".join("---:" for _ in tool_names) + "|")
    for name in dirs:
        vals = []
        for t in tool_names:
            m = results.get(name, {}).get(t, {})
            if "recall" in m:
                vals.append(f"{m['recall']:.3f}")
            else:
                vals.append("---")
        print(f"| {name} | {' | '.join(vals)} |")

    return 0


if __name__ == "__main__":
    sys.exit(main())
