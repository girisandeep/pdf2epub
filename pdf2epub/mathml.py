"""LaTeX -> MathML with a guard against model hallucination."""
from __future__ import annotations

import re
from xml.sax.saxutils import quoteattr

_WRAP = [(re.compile(r"^\s*\$\$?|\$\$?\s*$"), ""), (re.compile(r"^\s*\\\[|\\\]\s*$"), ""),
         (re.compile(r"\\begin\{(equation|align|gather|displaymath)\*?\}|\\end\{(equation|align|gather|displaymath)\*?\}"), ""),
         (re.compile(r"\\tag\*?\{[^}]*\}"), ""), (re.compile(r"\\label\{[^}]*\}"), ""),
         (re.compile(r"\\(?:displaystyle|textstyle|limits|nonumber|notag)\b"), "")]
_EQNO = re.compile(r"\(\s*(\d+(?:\.\d+)?[a-z]?)\s*\)\s*$")

_ENV_RE = re.compile(
    r"\\begin\{(array|cases|matrix|pmatrix|bmatrix|vmatrix|Bmatrix|smallmatrix|aligned|split)\*?\}"
    r"(?:\{[^}]*\})?"  # optional column spec like {rl}
    r"(.*?)"
    r"\\end\{\1\*?\}",
    re.DOTALL,
)


def _unwrap_env(tex: str) -> tuple[str, str | None, str | None]:
    """Strip matrix/cases/array environments, returning (body, left_delim, right_delim)."""
    m = _ENV_RE.search(tex)
    if not m:
        return tex, None, None
    env = m.group(1)
    body = m.group(2).strip()
    prefix = tex[:m.start()].strip()
    suffix = tex[m.end():].strip()
    delims = {
        "pmatrix": ("(", ")"), "bmatrix": ("[", "]"), "vmatrix": ("|", "|"),
        "Bmatrix": ("{", "}"), "cases": ("{", None),
    }
    left, right = delims.get(env, (None, None))
    combined = f"{prefix} {body} {suffix}".strip() if prefix or suffix else body
    return combined, left, right


def clean_latex(latex: str) -> str:
    for rx, rep in _WRAP:
        latex = rx.sub(rep, latex)
    return latex.strip()


def equation_number(alt: str) -> str | None:
    m = _EQNO.search(alt.strip())
    return f"({m.group(1)})" if m else None


def _symbols(s: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9]", s))


def consistent(latex: str, alt: str, threshold: float = 0.45) -> bool:
    """The PDF's own text for the region must be (mostly) accounted for in the recognised LaTeX."""
    want = _symbols(re.sub(r"\(\s*\d+(?:\.\d+)?[a-z]?\s*\)\s*$", "", alt))
    if len(want) < 2:
        return False
    have = _symbols(re.sub(r"\\(?=[A-Za-z])", "", latex))
    return len(want & have) / len(want) >= threshold


_TEXT = re.compile(r"\\(?:text|mathrm|textrm|mbox)\s*\{([^{}]*)\}")
_SPACED_PROSE = re.compile(
    r"(?:^|(?<=\s))"
    r"(?:[a-z]\s+){2,}[a-z]"  # 3+ single lowercase letters separated by whitespace
    r"(?:\s|$)",
)


def _strip_prose(tex: str) -> str:
    """Remove spaced-out prose the model clipped from surrounding text (e.g. 'w e s e t')."""
    return _SPACED_PROSE.sub("", tex).strip()


def _trustworthy(tex: str) -> bool:
    """Prose inside the formula (words in \\text{}) means the model clipped surrounding text: don't trust it."""
    return sum(len(t.split()) for t in _TEXT.findall(tex)) < 3


def _fully_converted(mathml_root) -> bool:
    """Allow MathML if at most a small fraction of text nodes contain unconverted backslash commands."""
    texts = [t for t in mathml_root.itertext() if t and t.strip()]
    if not texts:
        return True
    bad = sum(1 for t in texts if "\\" in t)
    if bad == 0:
        return True
    return bad / len(texts) < 0.15


_LEFT_RE = re.compile(r"\\left\s*([(\[|.{\\]|\\[|lrVert{}])")
_RIGHT_RE = re.compile(r"\\right\s*([)\]|.}\\]|\\[|rVert{}])")


def _balance_delimiters(tex: str) -> str:
    """Add invisible delimiters so every \\left has a matching \\right and vice versa."""
    lefts = list(_LEFT_RE.finditer(tex))
    rights = list(_RIGHT_RE.finditer(tex))
    diff = len(lefts) - len(rights)
    if diff > 0:
        tex = tex + " \\right." * diff
    elif diff < 0:
        tex = "\\left. " * (-diff) + tex
    return tex


_UNDERBRACE = re.compile(r"\\underbrace\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}\s*_\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")


def _simplify_underbrace(tex: str) -> str:
    """Replace \\underbrace{X}_{Y} with X (latex2mathml can't handle it)."""
    return _UNDERBRACE.sub(r"\1", tex)


_NS = "http://www.w3.org/1998/Math/MathML"


def _build_table(rows_text: str, left_d, right_d, parent, conv, etree):
    """Append an mtable (optionally fenced) to *parent*."""
    rows = [r.strip() for r in re.split(r"\\\\", rows_text) if r.strip()]
    container = parent
    if left_d or right_d:
        container = etree.SubElement(parent, f"{{{_NS}}}mrow")
        if left_d:
            mo = etree.SubElement(container, f"{{{_NS}}}mo")
            mo.text = left_d
    table = etree.SubElement(container, f"{{{_NS}}}mtable", columnalign="right left", columnspacing="0")
    for row in rows or [rows_text]:
        tr = etree.SubElement(table, f"{{{_NS}}}mtr")
        for cell in row.split("&"):
            td = etree.SubElement(tr, f"{{{_NS}}}mtd")
            cell = cell.strip()
            if cell:
                for child in etree.fromstring(conv.convert(cell, display="block").encode()):
                    td.append(child)
    if right_d:
        mo = etree.SubElement(container, f"{{{_NS}}}mo")
        mo.text = right_d


def _convert(tex: str, conv, etree):
    """Parsed <math> element for `tex`.  Multi-line/aligned input becomes an <mtable> built here, because
    latex2mathml emits an unescaped '&' for alignment points."""
    envs = list(_ENV_RE.finditer(tex))
    if not envs:
        rows = [r.strip() for r in re.split(r"\\\\", tex) if r.strip()]
        if len(rows) <= 1 and "&" not in tex:
            return etree.fromstring(conv.convert(tex, display="block").encode())
        body, left_d, right_d = tex, None, None
    elif len(envs) == 1:
        body, left_d, right_d = _unwrap_env(tex)
        rows = [r.strip() for r in re.split(r"\\\\", body) if r.strip()]
        if len(rows) <= 1 and "&" not in body and not left_d:
            return etree.fromstring(conv.convert(body, display="block").encode())
    else:
        # Multiple environments — convert each segment independently
        math = etree.Element(f"{{{_NS}}}math", nsmap={None: _NS}, display="block")
        mrow = etree.SubElement(math, f"{{{_NS}}}mrow")
        pos = 0
        delims = {
            "pmatrix": ("(", ")"), "bmatrix": ("[", "]"), "vmatrix": ("|", "|"),
            "Bmatrix": ("{", "}"), "cases": ("{", None),
        }
        for m in envs:
            before = tex[pos:m.start()].strip()
            if before:
                for child in etree.fromstring(conv.convert(before, display="block").encode()):
                    mrow.append(child)
            env = m.group(1)
            left_d, right_d = delims.get(env, (None, None))
            _build_table(m.group(2).strip(), left_d, right_d, mrow, conv, etree)
            pos = m.end()
        after = tex[pos:].strip()
        if after:
            for child in etree.fromstring(conv.convert(after, display="block").encode()):
                mrow.append(child)
        return math

    math = etree.Element(f"{{{_NS}}}math", nsmap={None: _NS}, display="block")
    _build_table(body, left_d, right_d, math, conv, etree)
    return math


def to_mathml(latex: str, alt: str, altimg: str | None = None) -> str | None:
    """MathML for a display equation, or None when it cannot be trusted (caller falls back to an image)."""
    try:
        import latex2mathml.converter as conv
        from lxml import etree
    except ImportError:
        return None
    tex = clean_latex(latex)
    if not tex or len(tex) > 2000 or not consistent(tex, alt):
        return None
    try:
        tex = _strip_prose(tex)
        if not tex or not _trustworthy(tex):
            return None
        tex = _balance_delimiters(tex)
        tex = _simplify_underbrace(tex)
        root = _convert(tex, conv, etree)
        if not _fully_converted(root):                          # unknown commands are left as literal text
            return None
        ml = etree.tostring(root, encoding="unicode")
    except Exception:
        return None
    attrs = f" alttext={quoteattr(re.sub(r'\\s+', ' ', alt)[:300])}"
    if altimg:
        attrs += f" altimg={quoteattr(altimg)}"
    return ml.replace("<math ", f"<math{attrs} ", 1)
