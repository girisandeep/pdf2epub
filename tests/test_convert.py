import re
import zipfile

import pytest
from lxml import etree

from pdf2epub import ConversionOptions, convert
from pdf2epub.converter import parse_pages

import make_pdfs
from epub_check import check

NS = {"x": "http://www.w3.org/1999/xhtml"}


@pytest.fixture(scope="module")
def pdfs(tmp_path_factory):
    d = tmp_path_factory.mktemp("pdfs")
    make_pdfs.book(str(d / "book.pdf"))
    make_pdfs.two_column(str(d / "twocol.pdf"))
    make_pdfs.hyphenated(str(d / "hyphen.pdf"))
    make_pdfs.footnotes(str(d / "footnotes.pdf"))
    make_pdfs.equations(str(d / "equations.pdf"))
    make_pdfs.crossrefs(str(d / "crossrefs.pdf"))
    make_pdfs.bibliography(str(d / "bibliography.pdf"))
    make_pdfs.algorithm(str(d / "algorithm.pdf"))
    make_pdfs.multi_author(str(d / "multi_author.pdf"))
    make_pdfs.symbol_footnotes(str(d / "symbol_footnotes.pdf"))
    make_pdfs.description_fallback(str(d / "description_fallback.pdf"))
    make_pdfs.equation_prose(str(d / "equation_prose.pdf"))
    return d


def run(pdfs, name, **kw):
    out = pdfs / f"{name}.epub"
    rep = convert(str(pdfs / f"{name}.pdf"), str(out), ConversionOptions(**kw))
    assert check(str(out)) == []
    z = zipfile.ZipFile(out)
    chapters = [etree.fromstring(z.read(n)) for n in sorted(z.namelist()) if n.startswith("OEBPS/chap")]
    return rep, chapters, z


def text(ch):
    return " ".join(ch.xpath("//x:body//text()", namespaces=NS))


def test_book_structure(pdfs):
    rep, chapters, z = run(pdfs, "book")
    assert rep.title == "The Synthetic Book" and rep.heading_source == "outline"
    assert len(chapters) == 3
    h = [(e.tag.split("}")[1], "".join(e.itertext())) for ch in chapters for e in ch.xpath("//x:h1|//x:h2", namespaces=NS)]
    assert h[0] == ("h1", "Chapter One: Beginnings") and ("h2", "A first section") in h
    first = chapters[0]
    assert first.xpath("//x:ul/x:li", namespaces=NS) and len(first.xpath("//x:ol/x:li", namespaces=NS)) == 3
    assert first.xpath("//x:strong[.='bold']", namespaces=NS) and first.xpath("//x:em[.='italic']", namespaces=NS)
    assert first.xpath("//x:a[@href='https://example.com/docs']", namespaces=NS)
    assert "def hello():\n    print('hi')" in "".join(first.xpath("//x:pre//text()", namespaces=NS))
    cells = [c.strip() for c in first.xpath("//x:table//x:td//text()|//x:table//x:th//text()", namespaces=NS)]
    assert cells[:3] == ["Name", "Qty", "Price"] and "$3.50" in cells
    num_cells = first.xpath("//x:table//x:td[@class='num']", namespaces=NS)
    assert len(num_cells) >= 3  # Qty and Price columns should be right-aligned
    assert not re.search(r"A Synthetic Test Book|Page \d", " ".join(text(c) for c in chapters))  # running heads gone


def test_paragraphs_not_split_across_pages(pdfs):
    _, chapters, _ = run(pdfs, "book")
    ps = [" ".join(p.itertext()) for p in chapters[2].xpath("//x:p", namespaces=NS)]
    assert len(ps) == 6   # six body paragraphs, no stray fragments
    assert all(p.rstrip().endswith(".") for p in ps if p.strip())


def test_two_column_reading_order(pdfs):
    rep, chapters, _ = run(pdfs, "twocol")
    heads = ["".join(h.itertext()) for ch in chapters for h in ch.xpath("//x:h1|//x:h2", namespaces=NS)]
    assert heads[0].startswith("Column-Aware") and [h for h in heads[1:]] == [f"{i}. Section Number {i}" for i in range(1, 8)]
    full = " ".join(text(c) for c in chapters)
    # no interleaving: each paragraph is a clean repetition of the sample sentence
    for p in re.findall(r"The quick brown fox.*?(?=The quick brown fox|$)", full)[:5]:
        assert "lazy dog" in p


def test_dehyphenation_keeps_compounds(pdfs):
    _, chapters, _ = run(pdfs, "hyphen")
    t = text(chapters[0])
    assert "international hyphenation" in t and "well-known" in t
    assert "arrangements" in t, "inflected words must be dehyphenated"
    assert "deployments" in t, "inflected words must be dehyphenated"


def test_footnotes_linked(pdfs):
    rep, chapters, _ = run(pdfs, "footnotes")
    ch = chapters[0]
    ref = ch.xpath("//x:a[@*[local-name()='type']='noteref']", namespaces=NS)
    note = ch.xpath("//x:aside[@*[local-name()='type']='footnote']", namespaces=NS)
    assert len(ref) == 1 and len(note) == 1 and rep.footnotes == 1
    assert ref[0].get("href") == "#" + note[0].get("id")
    assert "text of the first footnote" in "".join(note[0].itertext())


def test_symbol_footnotes(pdfs):
    """Footnote symbol ∗ adjacent to affiliation number must still be linked."""
    rep, chapters, z = run(pdfs, "symbol_footnotes")
    ch = chapters[0]
    ref = ch.xpath("//x:a[@*[local-name()='type']='noteref']", namespaces=NS)
    note = ch.xpath("//x:aside[@*[local-name()='type']='footnote']", namespaces=NS)
    assert len(ref) >= 1 and len(note) >= 1 and rep.footnotes >= 1
    assert "Equal contribution" in "".join(note[0].itertext())
    OPF_NS = {"opf": "http://www.idpf.org/2007/opf", "dc": "http://purl.org/dc/elements/1.1/"}
    opf = etree.fromstring(z.read("OEBPS/content.opf"))
    creator = opf.xpath("//dc:creator/text()", namespaces=OPF_NS)
    assert creator
    assert "∗" not in creator[0], "superscript ∗ should not be in author metadata"
    assert "1" not in creator[0].replace("Smith1", "").replace("Jones2", ""), \
        "affiliation numbers should not be in author metadata"


def test_page_selection_and_options(pdfs):
    assert parse_pages("2-3,5", 10) == [1, 2, 4] and parse_pages("8-", 10) == [7, 8, 9]
    rep, chapters, z = run(pdfs, "book", pages="1-2", cover="on")
    assert rep.pages == 2 and "OEBPS/images/cover.jpg" in z.namelist()


def test_ocr_fallback_on_scanned_pdf(pdfs):
    import pymupdf
    pytest.importorskip("rapidocr_onnxruntime")
    src = pymupdf.open(str(pdfs / "book.pdf"))
    out = pymupdf.open()
    pg = out.new_page(width=src[0].rect.width, height=src[0].rect.height)
    pg.insert_image(pg.rect, stream=src[0].get_pixmap(dpi=200).tobytes("png"))
    out.save(str(pdfs / "scan.pdf"))
    rep, chapters, _ = run(pdfs, "scan", cover="off")
    assert rep.ocr_pages == 1 and "Beginnings" in text(chapters[0])


def test_display_equation_becomes_image_with_alt(pdfs):
    rep, chapters, z = run(pdfs, "equations", cover="off")
    eq = chapters[0].xpath("//x:img[@class='equation']", namespaces=NS)
    assert rep.equations == 1 and len(eq) == 1
    assert "=" in eq[0].get("alt")
    eqno = chapters[0].xpath("//x:span[@class='eqno']", namespaces=NS)
    assert len(eqno) == 1 and "(1)" in eqno[0].text
    paras = [" ".join(p.itertext()) for p in chapters[0].xpath("//x:p", namespaces=NS)]
    assert len(paras) == 2 and paras[0].endswith("as follows:") and paras[1].startswith("where x and y")
    assert not chapters[0].xpath("//x:sup|//x:sub", namespaces=NS)      # no script soup left in the text


def test_equation_prose_barrier_and_inline_scripts(pdfs):
    """Text must not merge across a display equation, and prose with inline scripts stays as text."""
    rep, chapters, z = run(pdfs, "equation_prose", cover="off")
    ch = chapters[0]
    eq = ch.xpath("//x:img[@class='equation']", namespaces=NS)
    assert len(eq) >= 1
    paras = [" ".join(p.itertext()) for p in ch.xpath("//x:p", namespaces=NS)]
    pre = [p for p in paras if "following form" in p]
    post = [p for p in paras if "partition function" in p]
    assert pre, "paragraph before equation missing"
    assert post, "paragraph after equation missing"
    assert pre[0] != post[0], "pre-equation and post-equation text must not be merged"
    inline = [p for p in paras if "where" in p.lower() and "constant" in p.lower()]
    assert inline, "inline prose with scripts should stay as text, not become an equation image"
    for img in eq:
        alt = img.get("alt", "")
        assert "constant" not in alt, f"prose 'constant' should not be in equation alt: {alt}"
        assert "scale" not in alt.lower(), f"prose 'scale' should not be in equation alt: {alt}"


def test_ml_layout_regions_drive_structure(pdfs, monkeypatch):
    """The model only supplies regions/labels; a stub detector exercises the whole ML code path offline."""
    import pymupdf
    from pdf2epub import ml

    page = pymupdf.open(str(pdfs / "equations.pdf"))[0]
    num = page.search_for("(1)")[0]
    words = page.get_text("words")
    top = min(w[1] for w in words)
    regions = {0: [
        ml.Region("text", (70, top - 2, 540, 735 - 0), 0.99, 1),                 # paragraph 1
        ml.Region("formula", (240, num.y0 - 4, 520, num.y1 + 4), 0.95, 2),
        ml.Region("text", (70, num.y1 + 20, 540, 780), 0.99, 3),                  # paragraph 2
    ]}
    regions[0][0] = ml.Region("text", (70, top - 2, 540, num.y0 - 20), 0.99, 1)

    class Stub:
        def __init__(self, **kw):
            pass

        def detect(self, path, first, last):
            return regions

    monkeypatch.setattr(ml, "LayoutDetector", Stub)
    rep, chapters, _ = run(pdfs, "equations", cover="off", ml="on")
    eq = chapters[0].xpath("//x:img[@class='equation']", namespaces=NS)
    assert len(eq) == 1 and "(1)" in eq[0].get("alt")
    paras = [" ".join(p.itertext()) for p in chapters[0].xpath("//x:p", namespaces=NS)]
    assert len(paras) == 2 and paras[1].startswith("where x and y")


def test_ml_section_header_label_makes_heading(pdfs, monkeypatch):
    import pymupdf
    from pdf2epub import ml

    page = pymupdf.open(str(pdfs / "hyphen.pdf"))[0]
    hits = page.search_for("A new paragraph starts here")
    last = hits[-1]
    regions = {0: [ml.Region("section_header", (60, last.y0 - 2, 540, last.y1 + 2), 0.95, 1),
                   ml.Region("text", (60, 60, 540, last.y0 - 4), 0.95, 2)]}

    class Stub:
        def __init__(self, **kw):
            pass

        def detect(self, path, first, last_):
            return regions

    monkeypatch.setattr(ml, "LayoutDetector", Stub)
    rep, chapters, _ = run(pdfs, "hyphen", cover="off", ml="on")
    heads = ["".join(h.itertext()) for h in chapters[0].xpath("//x:h1|//x:h2|//x:h3", namespaces=NS)]
    assert rep.heading_source == "layout-model" and heads == ["A new paragraph starts here and is separate."]


def test_latex_to_mathml_guards():
    pytest.importorskip("latex2mathml")
    from pdf2epub.mathml import equation_number, to_mathml

    good = to_mathml(r"\mathcal { L } ( \theta ) = \frac { 1 } { L } \sum _ { i = 1 } ^ { N } x _ { i }",
                     "L(θ) = 1 L Σ i=1 xi (4)", "images/e.png")
    assert good and "<mfrac>" in good and 'altimg="images/e.png"' in good
    etree.fromstring(good.encode())
    aligned = to_mathml(r"a & = b + c \\ d & = e", "a = b + c d = e")
    assert aligned and aligned.count("<mtr>") == 2          # latex2mathml alone emits an invalid '&' here
    etree.fromstring(aligned.encode())
    assert to_mathml(r"\varlaiceneq a + b", "a + b") is None                          # unknown command
    assert to_mathml(r"\text { that the generic accumulator } = x", "that the generic accumulator = x") is None  # prose
    assert to_mathml(r"x = y", "completely unrelated words") is None                  # does not match the PDF text
    assert equation_number("L(x) = y (12)") == "(12)" and equation_number("no number") is None

    # balanced delimiters: unmatched \left gets \right. appended
    unmatched = to_mathml(r"p(\left( x_{t-1} | x_t \right) = \mathcal{N}\left( x; \mu, \sigma^2",
                          "p x t 1 x t N x mu sigma 2")
    assert unmatched is not None
    etree.fromstring(unmatched.encode())

    # cases environment
    cases = to_mathml(r"\begin{cases} x & \text{if } y > 0 \\ 0 & \text{otherwise} \end{cases}",
                      "x if y 0 0 otherwise")
    assert cases and "<mtable" in cases
    etree.fromstring(cases.encode())

    # underbrace renders with notation intact
    ub = to_mathml(r"a + \underbrace{b + c}_{n} + d", "a b c n d")
    assert ub is not None and "munder" in ub
    etree.fromstring(ub.encode())

    # spaced prose prefix is stripped
    prose_prefix = to_mathml(r"w e s e t \alpha_t = 1 - \beta_t", "we set alpha t 1 beta t")
    assert prose_prefix is not None
    etree.fromstring(prose_prefix.encode())


def test_ml_formula_latex_becomes_mathml(pdfs, monkeypatch):
    pytest.importorskip("latex2mathml")
    import pymupdf
    from pdf2epub import ml

    page = pymupdf.open(str(pdfs / "equations.pdf"))[0]
    num = page.search_for("(1)")[0]
    top = min(w[1] for w in page.get_text("words"))
    regions = {0: [ml.Region("text", (70, top - 2, 540, num.y0 - 20), 0.99, 1),
                   ml.Region("formula", (240, num.y0 - 4, 520, num.y1 + 4), 0.95, 2,
                             latex="x ^ { 2 } + y ^ { 2 } = z ^ { 2 }"),
                   ml.Region("text", (70, num.y1 + 20, 540, 780), 0.99, 3)]}

    class Stub:
        def __init__(self, **kw):
            assert kw.get("formulas") is True            # --mathml must request formula recognition

        def detect(self, path, first, last):
            return regions

    monkeypatch.setattr(ml, "LayoutDetector", Stub)
    rep, chapters, z = run(pdfs, "equations", cover="off", ml="on", mathml=True)
    M = {"m": "http://www.w3.org/1998/Math/MathML"}
    assert len(chapters[0].xpath("//m:math", namespaces=M)) == 1
    assert chapters[0].xpath("//x:span[@class='eqno']", namespaces=NS)[0].text == "(1)"
    assert 'properties="mathml"' in z.read("OEBPS/content.opf").decode()


def test_structured_table_rendering_spans_headers_and_gaps():
    from pdf2epub.analyze import DocStats
    from pdf2epub.model import Block, TableItem
    from pdf2epub.render import RenderCtx, render_blocks

    cells = [  # the model lists only non-empty cells; (r0,r1,c0,c1) with exclusive ends
        {"r0": 0, "r1": 2, "c0": 0, "c1": 1, "text": "Model", "head": True},
        {"r0": 0, "r1": 1, "c0": 1, "c1": 3, "text": "BLEU", "head": True},
        {"r0": 1, "r1": 2, "c0": 1, "c1": 2, "text": "EN-DE", "head": True},
        {"r0": 1, "r1": 2, "c0": 2, "c1": 3, "text": "EN-FR", "head": True},
        {"r0": 2, "r1": 3, "c0": 0, "c1": 1, "text": "ByteNet"},
        {"r0": 2, "r1": 3, "c0": 1, "c1": 2, "text": "23.75"},            # EN-FR cell is empty / unlisted
        {"r0": 3, "r1": 4, "c0": 0, "c1": 1, "text": "GNMT"},
        {"r0": 3, "r1": 4, "c0": 2, "c1": 3, "text": "39.92"},            # EN-DE cell is empty / unlisted
    ]
    t = TableItem(bbox=(0, 0, 1, 1), page=0, cells=cells, nrows=4, ncols=3)
    html = render_blocks([Block("table", 0, table=t)], RenderCtx(DocStats()), heading_id=lambda b: "")[0]
    doc = etree.fromstring(f'<div xmlns="http://www.w3.org/1999/xhtml">{html}</div>')
    assert doc.xpath("//x:th[@colspan='2' and .='BLEU']", namespaces=NS) and doc.xpath("//x:th[@rowspan='2' and .='Model']", namespaces=NS)
    assert len(doc.xpath("//x:thead/x:tr", namespaces=NS)) == 2 and len(doc.xpath("//x:tbody/x:tr", namespaces=NS)) == 2
    # every body row spans the full 3 columns, with empty cells filling the gaps
    for tr in doc.xpath("//x:tbody/x:tr", namespaces=NS):
        assert len(tr.xpath("x:td|x:th", namespaces=NS)) == 3
    row = [("".join(c.itertext())) for c in doc.xpath("//x:tbody/x:tr", namespaces=NS)[1].xpath("x:td", namespaces=NS)]
    assert row == ["GNMT", "", "39.92"]


def test_crossrefs(pdfs):
    """Cross-reference mentions in prose become internal links to their targets."""
    _, _, z = run(pdfs, "crossrefs")
    links: dict[str, str] = {}  # link text -> href
    targets: set[str] = set()
    for n in sorted(z.namelist()):
        if not n.startswith("OEBPS/chap"):
            continue
        doc = etree.fromstring(z.read(n))
        for a in doc.xpath("//x:a", namespaces=NS):
            href = a.get("href", "")
            text = "".join(a.itertext()).strip()
            if href and ("#xref" in href or "#h" in href):
                links[text] = href
        for el in doc.xpath("//*[@id]"):
            targets.add(el.get("id", ""))

    # Table 1 from caption should be linked in prose
    assert "Table 1" in links, f"Table 1 not linked; links: {links}"
    # the table anchor must actually exist
    anchor = links["Table 1"].split("#")[-1]
    assert anchor in targets, f"Table 1 anchor {anchor} not found; targets: {targets}"
    # Appendix A cross-reference
    assert "Appendix A" in links, f"Appendix A not linked; links: {links}"
    app_anchor = links["Appendix A"].split("#")[-1]
    assert app_anchor in targets, f"Appendix A anchor {app_anchor} not found; targets: {targets}"


def test_bibliography(pdfs):
    """Bibliography entries after a References heading become list items."""
    rep, chapters, _ = run(pdfs, "bibliography")
    ch = chapters[0]
    items = ch.xpath("//x:ul/x:li|//x:ol/x:li", namespaces=NS)
    texts = ["".join(li.itertext()).strip() for li in items]
    assert len(texts) >= 3, f"Expected >=3 bibliography items, got {len(texts)}: {texts}"
    assert any("[1]" in t and "Smith" in t for t in texts)
    assert any("[2]" in t and "Lee" in t for t in texts)
    assert any("[3]" in t and "Wang" in t for t in texts)


def test_algorithm(pdfs):
    """Algorithm pseudocode lines are merged into a single algorithm block."""
    _, chapters, _ = run(pdfs, "algorithm")
    ch = chapters[0]
    algo = ch.xpath("//x:div[@class='algorithm']", namespaces=NS)
    assert len(algo) >= 1, "No algorithm block found"
    pre_text = "".join(algo[0].xpath(".//x:pre//text()", namespaces=NS))
    assert "←" in pre_text or "theta" in pre_text.lower() or "Require" in pre_text
    assert "while" in pre_text.lower() or "return" in pre_text.lower()


def test_html_output(pdfs):
    """PDF converts to a single self-contained HTML file with TOC and images."""
    out = pdfs / "book.html"
    rep = convert(str(pdfs / "book.pdf"), str(out), ConversionOptions())
    assert out.exists()
    html = out.read_text()
    assert "<!DOCTYPE html>" in html
    assert "<title>The Synthetic Book</title>" in html
    assert '<nav id="toc">' in html
    assert "Chapter One: Beginnings" in html
    assert 'data-pagebreak="true"' in html
    assert (pdfs / "images").is_dir() or not rep.images


def test_page_list_and_metadata(pdfs):
    """EPUB contains page-list navigation, source metadata, and accessibility features."""
    _, _, z = run(pdfs, "book")
    OPF_NS = {"opf": "http://www.idpf.org/2007/opf", "dc": "http://purl.org/dc/elements/1.1/"}
    opf = etree.fromstring(z.read("OEBPS/content.opf"))
    assert opf.xpath("//dc:source", namespaces=OPF_NS), "dc:source missing"
    metas = [e.text for e in opf.xpath("//opf:meta[@property='schema:accessibilityFeature']", namespaces=OPF_NS)]
    assert "printPageNumbers" in metas, "printPageNumbers accessibility feature missing"

    nav = etree.fromstring(z.read("OEBPS/nav.xhtml"))
    page_list = nav.xpath("//x:nav[@*[local-name()='type']='page-list']", namespaces=NS)
    assert page_list, "page-list nav missing"
    page_links = page_list[0].xpath(".//x:a", namespaces=NS)
    assert len(page_links) >= 2, f"Expected >=2 page entries, got {len(page_links)}"
    pages = [a.text for a in page_links]
    assert pages == sorted(pages, key=int), "page-list not in order"

    for ch_doc in [etree.fromstring(z.read(n)) for n in sorted(z.namelist()) if n.startswith("OEBPS/chap")]:
        breaks = ch_doc.xpath("//x:span[@*[local-name()='type']='pagebreak']", namespaces=NS)
        for b in breaks:
            assert b.get("role") == "doc-pagebreak"
            assert b.get("id", "").startswith("pg-")


def test_multi_author_extraction(pdfs):
    _, _, z = run(pdfs, "multi_author")
    OPF_NS = {"opf": "http://www.idpf.org/2007/opf", "dc": "http://purl.org/dc/elements/1.1/"}
    opf = etree.fromstring(z.read("OEBPS/content.opf"))
    creator = opf.xpath("//dc:creator/text()", namespaces=OPF_NS)
    assert creator, "dc:creator missing"
    names = [n.strip() for n in creator[0].split(",")]
    assert "Alice Smith" in names
    assert "Bob Jones" in names
    assert "Carol Williams" in names


def test_abstract_as_description(pdfs):
    _, _, z = run(pdfs, "multi_author")
    OPF_NS = {"opf": "http://www.idpf.org/2007/opf", "dc": "http://purl.org/dc/elements/1.1/"}
    opf = etree.fromstring(z.read("OEBPS/content.opf"))
    desc = opf.xpath("//dc:description/text()", namespaces=OPF_NS)
    assert desc, "dc:description missing"
    assert "extraction of author names" in desc[0]


def test_description_fallback(pdfs):
    """When no abstract heading exists, the first substantial body paragraph becomes the description,
    skipping copyright/license text."""
    _, _, z = run(pdfs, "description_fallback")
    OPF_NS = {"opf": "http://www.idpf.org/2007/opf", "dc": "http://purl.org/dc/elements/1.1/"}
    opf = etree.fromstring(z.read("OEBPS/content.opf"))
    desc = opf.xpath("//dc:description/text()", namespaces=OPF_NS)
    assert desc, "dc:description missing — fallback should have used first body paragraph"
    assert "document formatting" in desc[0], f"expected body paragraph, got: {desc[0][:80]}"
    assert "permission" not in desc[0].lower(), "should have skipped copyright paragraph"


def test_compact_eq_numbers():
    from pdf2epub.render import _compact_eq_numbers

    assert _compact_eq_numbers("(1)") == "(1)"
    assert _compact_eq_numbers("(2), (3), (4)") == "(2)–(4)"
    assert _compact_eq_numbers("(8), (9), (10), (11), (12)") == "(8)–(12)"
    assert _compact_eq_numbers("(6), (7)") == "(6)–(7)"
    assert _compact_eq_numbers("(1), (3)") == "(1), (3)"  # non-consecutive
    assert _compact_eq_numbers("(1a)") == "(1a)"  # non-numeric
