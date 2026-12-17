"""Compare an original EPUB with a reconverted EPUB for round-trip fidelity.

Usage:
    python tests/roundtrip/compare.py original.epub reconverted.epub

Metrics:
    text_recall     fraction of original words found in reconverted
    text_precision  fraction of reconverted words that were in original
    heading_recall  fraction of original headings recovered
    image_count     original vs reconverted image counts
    table_count     original vs reconverted table counts
    paragraph_match fraction of original paragraphs with a close match
"""
from __future__ import annotations

import argparse
import difflib
import os
import re
import sys
import zipfile
from collections import Counter
from dataclasses import dataclass, field

from lxml import etree

NS = {"x": "http://www.w3.org/1999/xhtml"}
XHTML = "http://www.w3.org/1999/xhtml"
_LIGATURES = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"})


@dataclass
class EpubStats:
    words: Counter = field(default_factory=Counter)
    headings: list[str] = field(default_factory=list)
    paragraphs: list[str] = field(default_factory=list)
    image_count: int = 0
    table_count: int = 0
    language: str = ""
    total_text: str = ""


def _toks(s: str) -> Counter:
    return Counter(re.findall(r"[^\W_]+", s.lower().translate(_LIGATURES).replace("-", "")))


def _extract_stats(epub_path: str) -> EpubStats:
    st = EpubStats()
    all_text = []

    with zipfile.ZipFile(epub_path) as z:
        for name in sorted(z.namelist()):
            if not name.endswith((".xhtml", ".html")):
                continue
            # skip nav
            if "nav" in name.lower():
                continue
            try:
                doc = etree.fromstring(z.read(name))
            except Exception:
                continue

            # language
            if not st.language:
                lang = doc.get("lang") or doc.get("{http://www.w3.org/XML/1998/namespace}lang", "")
                if lang:
                    st.language = lang

            body = doc.find(f".//{{{XHTML}}}body")
            if body is None:
                body = doc.find(".//body")
            if body is None:
                continue

            def _local(el):
                t = el.tag
                return t.split("}")[-1] if "}" in t else t

            # headings
            for el in body.iter():
                local = _local(el)
                if local in ("h1", "h2", "h3", "h4", "h5", "h6"):
                    text = "".join(el.itertext()).strip()
                    if text:
                        st.headings.append(text)
                elif local == "p":
                    text = "".join(el.itertext()).strip()
                    if text and len(text) >= 10:
                        st.paragraphs.append(text)
                elif local == "img":
                    st.image_count += 1
                elif local == "table":
                    st.table_count += 1

            all_text.append(" ".join(body.itertext()))

    st.total_text = " ".join(all_text)
    st.words = _toks(st.total_text)
    return st


@dataclass
class CompareResult:
    text_recall: float = 0.0
    text_precision: float = 0.0
    heading_recall: float = 0.0
    heading_precision: float = 0.0
    para_match_rate: float = 0.0
    image_original: int = 0
    image_reconverted: int = 0
    table_original: int = 0
    table_reconverted: int = 0
    lang_match: bool = True
    orig_word_count: int = 0
    reconv_word_count: int = 0
    matched_headings: list[str] = field(default_factory=list)
    missing_headings: list[str] = field(default_factory=list)
    extra_headings: list[str] = field(default_factory=list)
    unmatched_paras: list[str] = field(default_factory=list)


def compare(original: str, reconverted: str) -> CompareResult:
    orig = _extract_stats(original)
    reconv = _extract_stats(reconverted)
    r = CompareResult()

    # word-level recall / precision
    common = sum((orig.words & reconv.words).values())
    r.orig_word_count = sum(orig.words.values())
    r.reconv_word_count = sum(reconv.words.values())
    r.text_recall = common / r.orig_word_count if r.orig_word_count else 1.0
    r.text_precision = common / r.reconv_word_count if r.reconv_word_count else 1.0

    # heading matching (fuzzy)
    orig_h = [h.lower().strip() for h in orig.headings]
    reconv_h = [h.lower().strip() for h in reconv.headings]
    matched = set()
    for oh in orig_h:
        best_ratio = 0.0
        best_idx = -1
        for j, rh in enumerate(reconv_h):
            if j in matched:
                continue
            ratio = difflib.SequenceMatcher(None, oh, rh).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_idx = j
        if best_ratio >= 0.6 and best_idx >= 0:
            matched.add(best_idx)
            r.matched_headings.append(orig.headings[orig_h.index(oh)])
        else:
            r.missing_headings.append(orig.headings[orig_h.index(oh)])
    r.extra_headings = [reconv.headings[j] for j in range(len(reconv_h)) if j not in matched]
    r.heading_recall = len(r.matched_headings) / len(orig_h) if orig_h else 1.0
    r.heading_precision = len(r.matched_headings) / len(reconv_h) if reconv_h else 1.0

    # paragraph matching (fuzzy, sample up to 100)
    sample = orig.paragraphs[:100]
    para_matched = 0
    for op in sample:
        op_words = set(re.findall(r"\w+", op.lower()))
        if len(op_words) < 3:
            para_matched += 1
            continue
        best = max(
            (len(op_words & set(re.findall(r"\w+", rp.lower()))) / len(op_words)
             for rp in reconv.paragraphs),
            default=0.0,
        )
        if best >= 0.5:
            para_matched += 1
        else:
            r.unmatched_paras.append(op[:100])
    r.para_match_rate = para_matched / len(sample) if sample else 1.0

    r.image_original = orig.image_count
    r.image_reconverted = reconv.image_count
    r.table_original = orig.table_count
    r.table_reconverted = reconv.table_count
    r.lang_match = orig.language.split("-")[0] == reconv.language.split("-")[0]

    return r


def print_report(r: CompareResult, orig_path: str, reconv_path: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"Round-trip comparison")
    print(f"  Original:    {orig_path}")
    print(f"  Reconverted: {reconv_path}")
    print(f"{'=' * 60}")
    print(f"  Text recall:     {r.text_recall:.4f}  ({r.orig_word_count} orig words)")
    print(f"  Text precision:  {r.text_precision:.4f}  ({r.reconv_word_count} reconv words)")
    print(f"  Heading recall:  {r.heading_recall:.4f}  ({len(r.matched_headings)}/{len(r.matched_headings) + len(r.missing_headings)})")
    print(f"  Heading prec.:   {r.heading_precision:.4f}")
    print(f"  Para match rate: {r.para_match_rate:.4f}")
    print(f"  Images:          {r.image_original} orig -> {r.image_reconverted} reconverted")
    print(f"  Tables:          {r.table_original} orig -> {r.table_reconverted} reconverted")
    print(f"  Language match:  {'yes' if r.lang_match else 'NO'}")
    if r.missing_headings:
        print(f"\n  Missing headings ({len(r.missing_headings)}):")
        for h in r.missing_headings[:10]:
            print(f"    - {h}")
    if r.extra_headings:
        print(f"\n  Extra headings ({len(r.extra_headings)}):")
        for h in r.extra_headings[:10]:
            print(f"    - {h}")
    if r.unmatched_paras:
        print(f"\n  Unmatched paragraphs ({len(r.unmatched_paras)}):")
        for p in r.unmatched_paras[:10]:
            print(f"    - {p}")
    print()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compare original EPUB with reconverted EPUB")
    ap.add_argument("original", help="original EPUB")
    ap.add_argument("reconverted", help="reconverted EPUB (from PDF)")
    a = ap.parse_args(argv)

    r = compare(a.original, a.reconverted)
    print_report(r, a.original, a.reconverted)
    sys.exit(0 if r.text_recall >= 0.8 else 1)


if __name__ == "__main__":
    main()
