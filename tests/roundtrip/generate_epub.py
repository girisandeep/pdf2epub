"""Generate test EPUBs with controlled content for round-trip testing.

Usage:
    python tests/roundtrip/generate_epub.py [--preset NAME] -o output.epub

Presets: diagrams, formulas, mixed, tables, text-heavy
"""
from __future__ import annotations

import argparse
import base64
import io
import os
import sys
import uuid
import zipfile
from dataclasses import dataclass, field
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


@dataclass
class Chapter:
    title: str
    body_html: str


@dataclass
class EpubContent:
    title: str = "Test Document"
    author: str = "Round-trip Test Generator"
    language: str = "en"
    chapters: list[Chapter] = field(default_factory=list)


def _fig_to_png(fig, dpi=150) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _img_tag(data: bytes, alt: str, name: str) -> tuple[str, str, bytes]:
    """Return (html_tag, image_filename, image_bytes)."""
    return f'<img src="{name}" alt="{alt}"/>', name, data


# ----------------------------------------------------------------- chart generators

def chart_line() -> tuple[str, str, bytes]:
    fig, ax = plt.subplots(figsize=(5, 3.5))
    x = np.linspace(0, 2 * np.pi, 100)
    ax.plot(x, np.sin(x), label="sin(x)")
    ax.plot(x, np.cos(x), label="cos(x)")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title("Trigonometric Functions")
    ax.legend(); ax.grid(True, alpha=0.3)
    return _img_tag(_fig_to_png(fig), "Line chart of sin and cos functions", "chart_line.png")


def chart_bar() -> tuple[str, str, bytes]:
    fig, ax = plt.subplots(figsize=(5, 3.5))
    categories = ["Physics", "Chemistry", "Biology", "Math", "CS"]
    values = [85, 72, 91, 78, 95]
    colors = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f"]
    ax.bar(categories, values, color=colors)
    ax.set_ylabel("Score"); ax.set_title("Department Scores")
    return _img_tag(_fig_to_png(fig), "Bar chart of department scores", "chart_bar.png")


def chart_scatter() -> tuple[str, str, bytes]:
    fig, ax = plt.subplots(figsize=(5, 3.5))
    np.random.seed(42)
    n = 50
    x = np.random.randn(n)
    y = 0.7 * x + np.random.randn(n) * 0.5
    ax.scatter(x, y, alpha=0.6, edgecolors="k", linewidth=0.5)
    z = np.polyfit(x, y, 1)
    ax.plot(np.sort(x), np.polyval(z, np.sort(x)), "r--", label=f"y = {z[0]:.2f}x + {z[1]:.2f}")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title("Scatter Plot with Linear Fit")
    ax.legend()
    return _img_tag(_fig_to_png(fig), "Scatter plot with linear regression fit", "chart_scatter.png")


def chart_pie() -> tuple[str, str, bytes]:
    fig, ax = plt.subplots(figsize=(4, 4))
    sizes = [35, 25, 20, 15, 5]
    labels = ["Python", "JavaScript", "Java", "C++", "Other"]
    ax.pie(sizes, labels=labels, autopct="%1.0f%%", startangle=90)
    ax.set_title("Programming Language Usage")
    return _img_tag(_fig_to_png(fig), "Pie chart of programming language usage", "chart_pie.png")


def chart_heatmap() -> tuple[str, str, bytes]:
    fig, ax = plt.subplots(figsize=(5, 4))
    np.random.seed(7)
    data = np.random.rand(5, 5)
    im = ax.imshow(data, cmap="YlOrRd")
    ax.set_xticks(range(5)); ax.set_yticks(range(5))
    ax.set_xticklabels(["A", "B", "C", "D", "E"])
    ax.set_yticklabels(["V", "W", "X", "Y", "Z"])
    ax.set_title("Correlation Matrix")
    fig.colorbar(im, ax=ax)
    return _img_tag(_fig_to_png(fig), "Heatmap of correlation matrix", "chart_heatmap.png")


def diagram_flowchart() -> tuple[str, str, bytes]:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    boxes = [
        (3, 8.5, "Input Data"),
        (3, 6.5, "Preprocess"),
        (3, 4.5, "Train Model"),
        (3, 2.5, "Evaluate"),
        (3, 0.5, "Deploy"),
    ]
    for x, y, text in boxes:
        ax.add_patch(plt.Rectangle((x, y), 4, 1.2, fill=True, facecolor="#d4e6f1",
                                    edgecolor="#2c3e50", linewidth=1.5, zorder=2))
        ax.text(x + 2, y + 0.6, text, ha="center", va="center", fontsize=11, zorder=3)
    for i in range(len(boxes) - 1):
        ax.annotate("", xy=(5, boxes[i + 1][1] + 1.2), xytext=(5, boxes[i][1]),
                     arrowprops=dict(arrowstyle="->", lw=1.5, color="#2c3e50"))
    ax.set_title("ML Pipeline Flowchart", fontsize=13, pad=10)
    return _img_tag(_fig_to_png(fig), "Flowchart showing ML pipeline: Input, Preprocess, Train, Evaluate, Deploy",
                    "diagram_flow.png")


def diagram_network() -> tuple[str, str, bytes]:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.set_xlim(-1, 7); ax.set_ylim(-1, 5); ax.axis("off")
    nodes = {"A": (0, 2), "B": (2, 4), "C": (2, 0), "D": (4, 3), "E": (4, 1), "F": (6, 2)}
    edges = [("A", "B"), ("A", "C"), ("B", "D"), ("C", "E"), ("D", "F"), ("E", "F"), ("B", "E")]
    for n1, n2 in edges:
        x1, y1 = nodes[n1]; x2, y2 = nodes[n2]
        ax.plot([x1, x2], [y1, y2], "k-", lw=1.2, zorder=1)
    for name, (x, y) in nodes.items():
        ax.add_patch(plt.Circle((x, y), 0.4, facecolor="#aed6f1", edgecolor="#2c3e50", lw=1.5, zorder=2))
        ax.text(x, y, name, ha="center", va="center", fontsize=12, fontweight="bold", zorder=3)
    ax.set_title("Network Graph", fontsize=13)
    return _img_tag(_fig_to_png(fig), "Network graph with 6 nodes A through F and 7 edges", "diagram_network.png")


def diagram_venn() -> tuple[str, str, bytes]:
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.set_xlim(-3, 3); ax.set_ylim(-2.5, 2.5); ax.axis("off")
    c1 = plt.Circle((-0.6, 0), 1.5, alpha=0.3, facecolor="#e74c3c", edgecolor="#c0392b", lw=2)
    c2 = plt.Circle((0.6, 0), 1.5, alpha=0.3, facecolor="#3498db", edgecolor="#2980b9", lw=2)
    ax.add_patch(c1); ax.add_patch(c2)
    ax.text(-1.4, 0, "Set A", ha="center", fontsize=12, fontweight="bold")
    ax.text(1.4, 0, "Set B", ha="center", fontsize=12, fontweight="bold")
    ax.text(0, 0, "A ∩ B", ha="center", fontsize=11)
    ax.set_title("Venn Diagram", fontsize=13)
    return _img_tag(_fig_to_png(fig), "Venn diagram showing intersection of Set A and Set B", "diagram_venn.png")


def formula_quadratic() -> tuple[str, str, bytes]:
    fig, ax = plt.subplots(figsize=(4, 1.2))
    ax.axis("off")
    ax.text(0.5, 0.5, r"$x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}$",
            fontsize=20, ha="center", va="center")
    return _img_tag(_fig_to_png(fig, dpi=200), "Quadratic formula: x = (-b ± sqrt(b²-4ac)) / 2a",
                    "formula_quadratic.png")


def formula_euler() -> tuple[str, str, bytes]:
    fig, ax = plt.subplots(figsize=(3, 1))
    ax.axis("off")
    ax.text(0.5, 0.5, r"$e^{i\pi} + 1 = 0$", fontsize=22, ha="center", va="center")
    return _img_tag(_fig_to_png(fig, dpi=200), "Euler's identity: e^(iπ) + 1 = 0", "formula_euler.png")


def formula_maxwell() -> tuple[str, str, bytes]:
    fig, ax = plt.subplots(figsize=(5, 2.5))
    ax.axis("off")
    eqs = [
        r"$\nabla \cdot \mathbf{E} = \frac{\rho}{\varepsilon_0}$",
        r"$\nabla \cdot \mathbf{B} = 0$",
        r"$\nabla \times \mathbf{E} = -\frac{\partial \mathbf{B}}{\partial t}$",
        r"$\nabla \times \mathbf{B} = \mu_0 \mathbf{J} + \mu_0 \varepsilon_0 \frac{\partial \mathbf{E}}{\partial t}$",
    ]
    for i, eq in enumerate(eqs):
        ax.text(0.5, 0.85 - i * 0.25, eq, fontsize=16, ha="center", va="center")
    return _img_tag(_fig_to_png(fig, dpi=200), "Maxwell's equations in differential form",
                    "formula_maxwell.png")


def formula_integral() -> tuple[str, str, bytes]:
    fig, ax = plt.subplots(figsize=(4, 1.2))
    ax.axis("off")
    ax.text(0.5, 0.5, r"$\int_0^\infty e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}$",
            fontsize=20, ha="center", va="center")
    return _img_tag(_fig_to_png(fig, dpi=200), "Gaussian integral: integral from 0 to infinity of e^(-x²) dx = sqrt(π)/2",
                    "formula_integral.png")


# ----------------------------------------------------------------- presets

def _preset_diagrams() -> EpubContent:
    book = EpubContent(title="Diagram-Heavy Test Document")
    imgs: dict[str, bytes] = {}

    # Chapter 1: Charts
    parts = []
    parts.append("<p>This chapter presents various types of statistical charts and data visualizations "
                 "commonly found in scientific publications.</p>")
    for gen, caption in [(chart_line, "Figure 1: Trigonometric functions plotted over one full period."),
                         (chart_bar, "Figure 2: Comparison of scores across five departments."),
                         (chart_scatter, "Figure 3: Scatter plot demonstrating linear correlation with fitted line."),
                         (chart_pie, "Figure 4: Distribution of programming language usage in 2024."),
                         (chart_heatmap, "Figure 5: Heatmap visualization of pairwise correlations.")]:
        tag, name, data = gen()
        imgs[name] = data
        parts.append(f'<figure>{tag}<figcaption>{caption}</figcaption></figure>')
        parts.append(f"<p>The visualization above ({caption.split(':')[0]}) illustrates a common pattern "
                     "in data analysis. Such charts are essential for communicating quantitative findings.</p>")
    book.chapters.append(Chapter("Data Visualizations", "\n".join(parts)))

    # Chapter 2: Diagrams
    parts = []
    parts.append("<p>Diagrams are essential tools for conveying structural and relational information "
                 "in technical documents.</p>")
    for gen, caption in [(diagram_flowchart, "Figure 6: Machine learning pipeline showing the five main stages."),
                         (diagram_network, "Figure 7: Network topology with six nodes and seven connections."),
                         (diagram_venn, "Figure 8: Set relationships depicted using a Venn diagram.")]:
        tag, name, data = gen()
        imgs[name] = data
        parts.append(f'<figure>{tag}<figcaption>{caption}</figcaption></figure>')
        parts.append("<p>The diagram above provides a structural overview that complements the textual description. "
                     "Such visual representations help readers quickly grasp complex relationships.</p>")
    book.chapters.append(Chapter("Structural Diagrams", "\n".join(parts)))

    # Chapter 3: Formulas with surrounding text
    parts = []
    parts.append("<p>Mathematical formulas are a fundamental part of scientific communication. "
                 "This chapter presents several well-known results from mathematics and physics.</p>")
    parts.append("<h3>The Quadratic Formula</h3>")
    parts.append("<p>For any quadratic equation of the form ax² + bx + c = 0, the solutions are given by:</p>")
    tag, name, data = formula_quadratic()
    imgs[name] = data
    parts.append(tag)
    parts.append("<p>This formula was first published by René Descartes in 1637.</p>")

    parts.append("<h3>Euler's Identity</h3>")
    parts.append("<p>Often called the most beautiful equation in mathematics, Euler's identity connects "
                 "five fundamental constants:</p>")
    tag, name, data = formula_euler()
    imgs[name] = data
    parts.append(tag)
    parts.append("<p>The identity links e (the base of natural logarithms), i (the imaginary unit), "
                 "π (the ratio of circumference to diameter), 1 (the multiplicative identity), "
                 "and 0 (the additive identity).</p>")

    parts.append("<h3>Maxwell's Equations</h3>")
    parts.append("<p>The four Maxwell equations describe how electric and magnetic fields are generated "
                 "and altered by each other and by charges and currents:</p>")
    tag, name, data = formula_maxwell()
    imgs[name] = data
    parts.append(tag)
    parts.append("<p>These equations form the foundation of classical electrodynamics, optics, "
                 "and electric circuits.</p>")

    parts.append("<h3>The Gaussian Integral</h3>")
    parts.append("<p>The Gaussian integral is a fundamental result in probability theory and quantum mechanics:</p>")
    tag, name, data = formula_integral()
    imgs[name] = data
    parts.append(tag)
    parts.append("<p>This integral appears in the normalization of the Gaussian distribution "
                 "and in Feynman path integrals.</p>")
    book.chapters.append(Chapter("Mathematical Formulas", "\n".join(parts)))

    # Chapter 4: Tables
    parts = []
    parts.append("<p>Tables organize data in rows and columns for easy comparison.</p>")
    parts.append("""<table>
<thead><tr><th>Element</th><th>Symbol</th><th>Atomic Number</th><th>Mass (u)</th></tr></thead>
<tbody>
<tr><td>Hydrogen</td><td>H</td><td>1</td><td>1.008</td></tr>
<tr><td>Helium</td><td>He</td><td>2</td><td>4.003</td></tr>
<tr><td>Lithium</td><td>Li</td><td>3</td><td>6.941</td></tr>
<tr><td>Carbon</td><td>C</td><td>6</td><td>12.011</td></tr>
<tr><td>Nitrogen</td><td>N</td><td>7</td><td>14.007</td></tr>
<tr><td>Oxygen</td><td>O</td><td>8</td><td>15.999</td></tr>
</tbody></table>""")
    parts.append("<p>Table 1: Properties of selected chemical elements.</p>")
    parts.append("<p>The periodic table organizes all known elements by their atomic number and chemical properties. "
                 "The elements shown above are among the most abundant in the universe.</p>")
    parts.append("""<table>
<thead><tr><th>Model</th><th>Parameters</th><th>Accuracy</th><th>F1 Score</th><th>Latency (ms)</th></tr></thead>
<tbody>
<tr><td>BERT-base</td><td>110M</td><td>92.3%</td><td>91.8</td><td>45</td></tr>
<tr><td>BERT-large</td><td>340M</td><td>93.7%</td><td>93.2</td><td>120</td></tr>
<tr><td>RoBERTa</td><td>355M</td><td>94.1%</td><td>93.9</td><td>125</td></tr>
<tr><td>DeBERTa</td><td>390M</td><td>94.8%</td><td>94.5</td><td>140</td></tr>
</tbody></table>""")
    parts.append("<p>Table 2: Comparison of transformer models on the benchmark dataset.</p>")
    book.chapters.append(Chapter("Data Tables", "\n".join(parts)))

    # Chapter 5: Mixed content
    parts = []
    parts.append("<p>Real documents typically mix text, images, formulas, and tables. This chapter "
                 "tests the converter's ability to handle interleaved content types.</p>")
    parts.append("<h3>Statistical Analysis</h3>")
    parts.append("<p>We collected data from 500 participants across three experimental conditions. "
                 "The results are summarized in the following chart:</p>")
    tag, name, data = chart_bar()
    name = "chart_bar2.png"
    tag = f'<img src="{name}" alt="Bar chart of department scores"/>'
    imgs[name] = data
    parts.append(tag)
    parts.append("<p>A one-way ANOVA revealed significant differences between groups, "
                 "F(4, 495) = 12.34, p &lt; 0.001. Post-hoc Tukey tests showed that the CS department "
                 "scored significantly higher than Chemistry (p &lt; 0.01) and Math (p &lt; 0.05).</p>")
    parts.append("""<table>
<thead><tr><th>Group</th><th>Mean</th><th>SD</th><th>n</th></tr></thead>
<tbody>
<tr><td>Physics</td><td>85.2</td><td>12.3</td><td>100</td></tr>
<tr><td>Chemistry</td><td>72.1</td><td>15.7</td><td>100</td></tr>
<tr><td>Biology</td><td>91.4</td><td>8.9</td><td>100</td></tr>
<tr><td>Math</td><td>78.3</td><td>14.2</td><td>100</td></tr>
<tr><td>CS</td><td>95.1</td><td>6.5</td><td>100</td></tr>
</tbody></table>""")
    parts.append("<p>Table 3: Descriptive statistics by department.</p>")
    parts.append("<h3>Network Analysis</h3>")
    parts.append("<p>The communication network between research teams was analyzed using graph theory metrics. "
                 "The betweenness centrality of each node was computed:</p>")
    tag, name, data = diagram_network()
    name = "diagram_network2.png"
    tag = f'<img src="{name}" alt="Network graph with 6 nodes A through F and 7 edges"/>'
    imgs[name] = data
    parts.append(tag)
    parts.append("<p>Node D exhibited the highest betweenness centrality (0.42), suggesting it serves as "
                 "a critical bridge in the communication network. Removing this node would significantly "
                 "increase the average path length between remaining nodes.</p>")
    book.chapters.append(Chapter("Mixed Content", "\n".join(parts)))

    book._images = imgs
    return book


PRESETS = {
    "diagrams": _preset_diagrams,
}


# ----------------------------------------------------------------- EPUB writer

_CONTAINER = '''<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>
</container>'''

_STYLE = '''
body { font-family: Georgia, serif; line-height: 1.6; margin: 2em; }
h1 { font-size: 1.6em; margin-top: 1.5em; }
h2 { font-size: 1.4em; margin-top: 1.2em; }
h3 { font-size: 1.2em; margin-top: 1em; }
p { margin: 0.6em 0; text-indent: 0; }
img { max-width: 100%; display: block; margin: 1em auto; }
figure { margin: 1em 0; text-align: center; }
figcaption { font-size: 0.9em; font-style: italic; margin-top: 0.3em; }
table { border-collapse: collapse; margin: 1em auto; }
th, td { border: 1px solid #666; padding: 0.4em 0.8em; text-align: left; }
th { background: #eee; font-weight: bold; }
'''


def write_epub(content: EpubContent, path: str) -> None:
    uid = str(uuid.uuid4())
    imgs: dict[str, bytes] = getattr(content, "_images", {})

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml", _CONTAINER)
        z.writestr("OEBPS/style.css", _STYLE)

        # write images
        for name, data in imgs.items():
            z.writestr(f"OEBPS/{name}", data)

        # write chapters
        chap_files = []
        for ci, ch in enumerate(content.chapters):
            fname = f"chap{ci + 1:03d}.xhtml"
            chap_files.append(fname)
            xhtml = (f'<?xml version="1.0" encoding="utf-8"?>\n'
                     f'<html xmlns="http://www.w3.org/1999/xhtml" lang="{content.language}">\n'
                     f'<head><meta charset="utf-8"/><title>{ch.title}</title>'
                     f'<link rel="stylesheet" type="text/css" href="style.css"/></head>\n'
                     f'<body>\n<h1>{ch.title}</h1>\n{ch.body_html}\n</body></html>')
            z.writestr(f"OEBPS/{fname}", xhtml)

        # content.opf
        manifest = ['<item id="style" href="style.css" media-type="text/css"/>',
                     '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>']
        spine = []
        for ci, fname in enumerate(chap_files):
            mid = f"ch{ci + 1}"
            manifest.append(f'<item id="{mid}" href="{fname}" media-type="application/xhtml+xml"/>')
            spine.append(f'<itemref idref="{mid}"/>')
        for name in imgs:
            mid = name.replace(".", "_")
            mt = "image/png" if name.endswith(".png") else "image/jpeg"
            manifest.append(f'<item id="{mid}" href="{name}" media-type="{mt}"/>')

        opf = (f'<?xml version="1.0" encoding="utf-8"?>\n'
               f'<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">\n'
               f'<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
               f'  <dc:identifier id="uid">urn:uuid:{uid}</dc:identifier>\n'
               f'  <dc:title>{content.title}</dc:title>\n'
               f'  <dc:language>{content.language}</dc:language>\n'
               f'  <dc:creator>{content.author}</dc:creator>\n'
               f'  <meta property="dcterms:modified">2026-01-01T00:00:00Z</meta>\n'
               f'</metadata>\n'
               f'<manifest>\n{"".join(m + chr(10) for m in manifest)}</manifest>\n'
               f'<spine>\n{"".join(s + chr(10) for s in spine)}</spine>\n'
               f'</package>')
        z.writestr("OEBPS/content.opf", opf)

        # nav.xhtml
        toc_items = "".join(f'<li><a href="{chap_files[i]}">{ch.title}</a></li>'
                            for i, ch in enumerate(content.chapters))
        nav = (f'<?xml version="1.0" encoding="utf-8"?>\n'
               f'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" '
               f'lang="{content.language}">\n'
               f'<head><meta charset="utf-8"/><title>Contents</title></head>\n'
               f'<body>\n<nav epub:type="toc" id="toc"><h1>Contents</h1>\n'
               f'<ol>{toc_items}</ol></nav>\n</body></html>')
        z.writestr("OEBPS/nav.xhtml", nav)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate test EPUBs for round-trip testing")
    ap.add_argument("--preset", default="diagrams", choices=list(PRESETS.keys()))
    ap.add_argument("-o", "--output", required=True, help="output EPUB path")
    a = ap.parse_args(argv)

    content = PRESETS[a.preset]()
    write_epub(content, a.output)
    print(f"Generated {a.output} ({len(content.chapters)} chapters, preset={a.preset})")


if __name__ == "__main__":
    main()
