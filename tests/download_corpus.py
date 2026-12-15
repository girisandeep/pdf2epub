#!/usr/bin/env python3
"""Download additional corpus documents for benchmark diversity.

The base corpus (adam, attention, bert, ddpm, gpt3, irs_pub, kalman, lora,
mamba, resnet, shannon, thinkpython, vae, wiki_de, wiki_en) is assumed to
already exist. This script adds documents that broaden the benchmark across
domains: economics, law, government, linguistics, and pure math.

Each PDF is saved as {dir_name}/{dir_name}.pdf to match the convention
expected by run_corpus.py and benchmark.py.
"""
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")

DOWNLOADS = {
    "arxiv_econ": {
        "url": "https://arxiv.org/pdf/2301.13685",
        "desc": "Economics paper with tables and footnotes",
    },
    "arxiv_vision": {
        "url": "https://arxiv.org/pdf/2010.11929",
        "desc": "ViT paper — dense figures and tables",
    },
    "arxiv_math_heavy": {
        "url": "https://arxiv.org/pdf/2205.11487",
        "desc": "FlashAttention — math-heavy with algorithms and proofs",
    },
    "bayesopt": {
        "url": "https://arxiv.org/pdf/1807.02811",
        "desc": "Bayesian optimisation tutorial — equations and figures",
    },
    "cs_law": {
        "url": "https://arxiv.org/pdf/2402.04116",
        "desc": "CS + law — footnotes and legal citations",
    },
    "economics": {
        "url": "https://arxiv.org/pdf/1403.5765",
        "desc": "Economics paper — tables and narrative",
    },
    "linguistics": {
        "url": "https://arxiv.org/pdf/2305.14992",
        "desc": "Linguistics/NLP — parse trees and attention maps",
    },
    "math_proof": {
        "url": "https://arxiv.org/pdf/2310.06786",
        "desc": "Math proofs — theorems, lemmas, heavy notation",
    },
    "nist_ai": {
        "url": "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf",
        "desc": "NIST AI Risk Management Framework (US gov, public domain)",
    },
    "nlp_tables": {
        "url": "https://arxiv.org/pdf/2009.03300",
        "desc": "MMLU benchmark — dense comparison tables",
    },
    "pure_math": {
        "url": "https://arxiv.org/pdf/2310.05328",
        "desc": "Pure math — proof-heavy with Unicode math symbols",
    },
    "robotics": {
        "url": "https://arxiv.org/pdf/2305.20081",
        "desc": "Robotics — algorithms, figures with captions",
    },
    "survey_llm": {
        "url": "https://arxiv.org/pdf/2303.18223",
        "desc": "LLM survey — 144 pages, massive TOC",
    },
}


def main():
    for name, info in sorted(DOWNLOADS.items()):
        dest_dir = os.path.join(CORPUS, name)
        os.makedirs(dest_dir, exist_ok=True)
        dest = os.path.join(dest_dir, f"{name}.pdf")
        if os.path.exists(dest) and os.path.getsize(dest) > 1000:
            print(f"  {name}: already exists ({os.path.getsize(dest)} bytes)")
            continue
        print(f"  {name}: downloading {info['desc']}...")
        try:
            data = urllib.request.urlopen(info["url"], timeout=60).read()
            if len(data) < 1000:
                print(f"  {name}: FAILED (only {len(data)} bytes)")
                continue
            with open(dest, "wb") as f:
                f.write(data)
            print(f"  {name}: OK ({len(data)} bytes)")
        except Exception as e:
            print(f"  {name}: FAILED ({e})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
