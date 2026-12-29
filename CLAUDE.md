# pdf2epub - Claude Code Project Guide

## Project Overview

Layout-aware, structure-preserving PDF to EPUB 3 converter. Published on PyPI as `pdf2epub3`.

## Git & Commits

- **No Claude attribution.** Never add `Co-Authored-By: Claude` lines to commits.
- Push after each commit unless told otherwise.
- Remote uses SSH host alias `github-girisandeep` (maps to github.com with a specific key). On a new machine, configure `~/.ssh/config` accordingly or use `git@github.com:girisandeep/pdf2epub.git`.

## Architecture

Pipeline: **extract** -> **analyze** -> **convert** -> **render** -> **epub**

| File | Role |
|------|------|
| `model.py` | Data model: `Span`, `Line`, `ImageItem`, `TableItem`, `Block`, `PageData` |
| `extract.py` | Per-page extraction: text lines, images, tables, equations, OCR |
| `text.py` | Text helpers: cleaning, word segmentation, dehyphenation, language detection |
| `analyze.py` | Document-level analysis: headings, lists, footnotes, block classification |
| `converter.py` | Orchestrator: chapter splitting, cross-references, metadata, calls render |
| `render.py` | HTML rendering: blocks to XHTML, inline formatting, equation divs |
| `epub.py` | EPUB packaging: OPF, nav, zip structure |
| `formulas.py` | Equation detection and clustering |
| `ml.py` | ML layout model integration (docling) |
| `layout.py` | Column detection, reading order |
| `mathml.py` | LaTeX-to-MathML conversion |
| `cli.py` | CLI entry point |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"           # core + test deps
pip install -e ".[ocr]"          # adds RapidOCR for scanned PDFs
pip install -e ".[ml]"           # adds docling layout model
```

## Testing

### Unit tests
```bash
pytest tests/test_convert.py
```

### Corpus benchmark (primary quality gate)
```bash
# Download test corpus (not in repo, .gitignore'd)
python tests/fetch_corpus.py
python tests/download_corpus.py
python tests/download_corpus_extended.py

# Run benchmark against baseline (49 docs, 1850 pages)
python tests/run_corpus.py --workers 4

# Update baseline after intentional changes
python tests/run_corpus.py --workers 4 --update-baseline

# Run subset
python tests/run_corpus.py attention bert lora

# With ML layout model
python tests/run_corpus.py --ml --workers 1
```

Regressions are flagged when: recall/precision drops >0.005, fragments increase >2%, duplicates increase, or valid EPUB becomes invalid.

### Round-trip test (OCR quality)
```bash
python tests/roundtrip/run.py                    # default preset
python tests/roundtrip/run.py --preset diagrams  # with figures
python tests/roundtrip/run.py --epub some.epub   # test existing EPUB
```

### Competitive benchmark
```bash
python tests/benchmark.py --tools pdf2epub calibre
python tests/benchmark.py --summary-only --markdown
```

## Current Quality (49 docs, 1850 pages)

- Text recall: 0.963, precision: 0.983, F1: 0.973
- Valid EPUBs: 48/49
- 2098 headings, 430 tables, 2547 images, 815 equations
- 9.4 pages/sec

## Known Gaps

- **Table fragmentation**: Large multi-part tables (e.g., LoRA appendix) split into many sub-tables. The `_ruled_tables` and `_grid_from_words` functions in `extract.py` need better row-group merging.
- **OCR headings**: 3/11 OCR headings missed when box heights are too close to body text. `_ocr_size_heading_fallback` in `analyze.py` uses 1.15x threshold.
- **Figure text recall**: Text inside rasterized figures (e.g., architecture diagrams) is correctly captured as images but counts as "missing" in recall metrics.
- **Bibliography linking**: Some citation keys don't match between in-text refs and bib entries (e.g., neural_ode "Che et al., 2018").
- **Custom math fonts**: Heuristic `s.size < 1.0` in `extract.py` `_math_profile` catches tiny-font math but may be fragile.

## Key Design Decisions

- OCR lines carry `ocr=True` flag; size-snapping uses `_snap_ocr_size` to preserve heading/body distinction.
- Word segmentation (`segment_ocr_words` in `text.py`) uses DP with system dictionary for concatenated OCR words.
- Equation clusters use relaxed x-range checks (`adjacent_x`) to absorb fraction numerators/denominators.
- Short paragraphs before equations are absorbed as "eq-lead" text in the equation div; their xref anchors are preserved via `_eq_lead_anchor` in `render.py`.
