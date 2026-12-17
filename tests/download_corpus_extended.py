#!/usr/bin/env python3
"""Download additional corpus documents to broaden benchmark coverage.

Adds documents across new dimensions:
- Medical/biomedical papers (dense tables, complex formatting)
- Longer textbooks and manuals
- Multi-column conference proceedings
- Government/policy with complex layouts
- Non-English (French, Spanish)
- Scanned-like PDFs (older typesetting)
- Heavily-tabled documents
"""
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")

DOWNLOADS = {
    "dropout": {
        "url": "https://arxiv.org/pdf/1207.0580",
        "desc": "Dropout paper — algorithms, tables, math",
    },
    "gan": {
        "url": "https://arxiv.org/pdf/1406.2661",
        "desc": "GAN paper — math-heavy, algorithm box, short",
    },
    "diffusion_beats_gan": {
        "url": "https://arxiv.org/pdf/2105.05233",
        "desc": "Dense figures, comparison tables, 2-column",
    },
    "word2vec": {
        "url": "https://arxiv.org/pdf/1301.3781",
        "desc": "Word2vec — tables, equations, short paper",
    },
    "alphafold": {
        "url": "https://arxiv.org/pdf/2203.15556",
        "desc": "AlphaFold multimer — biomedical, tables, figures",
    },
    "clip": {
        "url": "https://arxiv.org/pdf/2103.00020",
        "desc": "CLIP paper — 48 pages, many figures and tables",
    },
    "yolo": {
        "url": "https://arxiv.org/pdf/1506.02640",
        "desc": "YOLO — dense figures, detection grids",
    },
    "batch_norm": {
        "url": "https://arxiv.org/pdf/1502.03167",
        "desc": "Batch normalization — algorithms, math, tables",
    },
    "retnet": {
        "url": "https://arxiv.org/pdf/2307.08621",
        "desc": "RetNet — recent paper, equations, comparisons",
    },
    "wiki_fr": {
        "url": "https://fr.wikipedia.org/api/rest_v1/page/pdf/Albert_Einstein",
        "desc": "French Wikipedia — non-English, tables, images",
    },
    "wiki_es": {
        "url": "https://es.wikipedia.org/api/rest_v1/page/pdf/Alan_Turing",
        "desc": "Spanish Wikipedia — non-English, infoboxes",
    },
    "gpt4_report": {
        "url": "https://arxiv.org/pdf/2303.08774",
        "desc": "GPT-4 technical report — 100 pages, dense tables, figures",
    },
    "detr": {
        "url": "https://arxiv.org/pdf/2005.12872",
        "desc": "DETR — object detection, complex figures",
    },
    "neural_ode": {
        "url": "https://arxiv.org/pdf/1806.07366",
        "desc": "Neural ODE — math-heavy, proof appendix",
    },
    "stable_diffusion": {
        "url": "https://arxiv.org/pdf/2112.10752",
        "desc": "Stable Diffusion — many figures, tables, 2-column",
    },
    "rlhf": {
        "url": "https://arxiv.org/pdf/2203.02155",
        "desc": "InstructGPT — RLHF, tables, figures, long paper",
    },
    "chinchilla": {
        "url": "https://arxiv.org/pdf/2203.15556",
        "desc": "Chinchilla scaling laws — dense tables, math",
    },
    "sparse_transformer": {
        "url": "https://arxiv.org/pdf/1904.10509",
        "desc": "Sparse Transformer — math, algorithms, figures",
    },
}


def main():
    total = len(DOWNLOADS)
    success = 0
    for name, info in sorted(DOWNLOADS.items()):
        dest_dir = os.path.join(CORPUS, name)
        os.makedirs(dest_dir, exist_ok=True)
        dest = os.path.join(dest_dir, f"{name}.pdf")
        if os.path.exists(dest) and os.path.getsize(dest) > 1000:
            print(f"  {name}: already exists ({os.path.getsize(dest)} bytes)")
            success += 1
            continue
        print(f"  {name}: downloading {info['desc']}...")
        try:
            req = urllib.request.Request(info["url"], headers={
                "User-Agent": "Mozilla/5.0 pdf2epub-test"
            })
            data = urllib.request.urlopen(req, timeout=120).read()
            if len(data) < 1000:
                print(f"  {name}: FAILED (only {len(data)} bytes)")
                continue
            if data[:4] != b"%PDF":
                print(f"  {name}: FAILED (not a PDF)")
                continue
            with open(dest, "wb") as f:
                f.write(data)
            print(f"  {name}: OK ({len(data)} bytes)")
            success += 1
        except Exception as e:
            print(f"  {name}: FAILED ({e})")
    print(f"\n{success}/{total} documents ready")
    return 0


if __name__ == "__main__":
    sys.exit(main())
