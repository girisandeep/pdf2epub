"""Optional deep-learning layout analysis (Docling's layout model, RT-DETRv2 based, Apache-2.0).

The model only supplies *regions and labels* (title, section_header, text, list_item, caption,
footnote, formula, picture, table, page_header, page_footer, code ...).  All text, fonts and
geometry still come from the PDF itself, so nothing is ever mis-read by the model.

Install:  pip install 'docling'   (pulls torch).  Weights are fetched from Hugging Face on first use.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass

log = logging.getLogger("pdf2epub")

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "pdf2epub", "layout")
MODEL_TAG = "docling-layout-heron-101/v1"


@dataclass
class Region:
    label: str
    bbox: tuple[float, float, float, float]      # PDF points, top-left origin (same as PyMuPDF)
    score: float
    id: int = 0
    latex: str = ""                             # recognised LaTeX for formula regions (formulas=True)
    table: dict | None = None                   # TableFormer structure for table regions (tables=True)


class LayoutDetector:
    def __init__(self, min_score: float = 0.35, cache: bool = True, formulas: bool = False,
                 tables: bool = False):
        try:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.layout_model_specs import DOCLING_LAYOUT_HERON_101
            from docling.datamodel.pipeline_options import LayoutOptions, PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption
        except ImportError as e:
            raise ImportError("ML layout analysis needs Docling: pip install docling") from e
        self.min_score, self.cache, self.formulas, self.tables = min_score, cache, formulas, tables
        opts = PdfPipelineOptions(
            do_ocr=False, do_table_structure=tables, do_formula_enrichment=formulas,
            layout_options=LayoutOptions(model_spec=DOCLING_LAYOUT_HERON_101),
        )
        if tables:
            from docling.datamodel.pipeline_options import TableFormerMode
            opts.table_structure_options.mode = TableFormerMode.ACCURATE
            opts.table_structure_options.do_cell_matching = True
        dev = os.environ.get("PDF2EPUB_DEVICE", "auto").lower()          # auto | cpu | mps | cuda
        if dev != "auto":
            from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
            opts.accelerator_options = AcceleratorOptions(device=AcceleratorDevice(dev))
        self._conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})

    def _key(self, path: str, first: int, last: int) -> str:
        h = hashlib.sha1()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        h.update(f"{MODEL_TAG}:{first}:{last}:{self.min_score}:f{int(self.formulas)}t{int(self.tables)}".encode())
        return os.path.join(CACHE_DIR, h.hexdigest() + ".json")

    @staticmethod
    def _attach_latex(res, out: dict[int, list[Region]]) -> None:
        """Give each formula region the LaTeX of the document item that overlaps it most."""
        for item, _ in res.document.iterate_items():
            if str(item.label.value) != "formula" or not getattr(item, "text", ""):
                continue
            for prov in item.prov:
                h = res.document.pages[prov.page_no].size.height
                b = prov.bbox.to_top_left_origin(h)
                best, best_ov = None, 0.0
                for r in out.get(prov.page_no - 1, []):
                    if r.label != "formula":
                        continue
                    w = min(b.r, r.bbox[2]) - max(b.l, r.bbox[0])
                    hh = min(b.b, r.bbox[3]) - max(b.t, r.bbox[1])
                    ov = max(w, 0) * max(hh, 0)
                    if ov > best_ov:
                        best, best_ov = r, ov
                if best is not None and not best.latex:
                    best.latex = item.text

    @staticmethod
    def _attach_tables(res, out: dict[int, list[Region]]) -> None:
        """Give each table region the cell grid (with spans and header flags) of the matching document table."""
        for t in res.document.tables:
            data = getattr(t, "data", None)
            if data is None or not getattr(data, "table_cells", None):
                continue
            for prov in t.prov:
                h = res.document.pages[prov.page_no].size.height
                b = prov.bbox.to_top_left_origin(h)
                best, best_ov = None, 0.0
                for r in out.get(prov.page_no - 1, []):
                    if r.label != "table":
                        continue
                    ov = max(min(b.r, r.bbox[2]) - max(b.l, r.bbox[0]), 0) * max(min(b.b, r.bbox[3]) - max(b.t, r.bbox[1]), 0)
                    if ov > best_ov:
                        best, best_ov = r, ov
                if best is None or best.table:
                    continue
                cells = []
                for c in data.table_cells:
                    cb = c.bbox.to_top_left_origin(h) if getattr(c, "bbox", None) is not None else None
                    cells.append({"r0": c.start_row_offset_idx, "r1": c.end_row_offset_idx,
                                  "c0": c.start_col_offset_idx, "c1": c.end_col_offset_idx,
                                  "text": c.text or "", "head": bool(c.column_header),
                                  "rhead": bool(c.row_header),
                                  "bbox": [cb.l, cb.t, cb.r, cb.b] if cb is not None else None})
                best.table = {"nrows": data.num_rows, "ncols": data.num_cols, "cells": cells}

    def detect(self, path: str, first: int, last: int) -> dict[int, list[Region]]:
        """Regions per 0-based page index for pages first..last (inclusive)."""
        cp = self._key(path, first, last)
        if self.cache and os.path.exists(cp):
            raw = json.load(open(cp))
            return {int(p): [Region(**r) for r in rs] for p, rs in raw.items()}
        res = self._conv.convert(path, page_range=(first + 1, last + 1))
        out: dict[int, list[Region]] = {}
        for pg in res.pages:
            if pg.predictions is None or pg.predictions.layout is None:
                continue
            regs = []
            for c in pg.predictions.layout.clusters:
                if c.confidence < self.min_score:
                    continue
                b = c.bbox.to_top_left_origin(pg.size.height)
                regs.append(Region(c.label.value, (b.l, b.t, b.r, b.b), float(c.confidence)))
            regs.sort(key=lambda r: (r.bbox[1], r.bbox[0]))
            for i, r in enumerate(regs):
                r.id = (pg.page_no - 1) * 1000 + i
            out[pg.page_no - 1] = regs
        if self.formulas:
            self._attach_latex(res, out)
        if self.tables:
            self._attach_tables(res, out)
        if self.cache:
            os.makedirs(CACHE_DIR, exist_ok=True)
            json.dump({p: [r.__dict__ for r in rs] for p, rs in out.items()}, open(cp, "w"))
        return out
