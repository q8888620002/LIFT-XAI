"""Trim AI-CoScientist hypotheses on the physician rating site to the hypothesis itself.

The raw AI-CoScientist export puts the whole evolved proposal into each
mechanism description (~4k chars): feature definition, hypothesis, mechanism,
then analysis plan, mediation models, falsification rules, ethics notes.

This script keeps only the sections that state the hypothesis and its
mechanism.  It is purely rule-based and verbatim: every kept sentence is an
unmodified substring of the raw text, no LLM is involved, nothing is reworded.
The full raw text is preserved as ``original_description``.

Usage (repo root):
  python ALEX/baselines/extract_ai_coscientist_hypothesis.py [--root docs/agent] [--dry-run]
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# "Header name (optional qualifier):" at the start of the text or of a sentence.
HEADER = re.compile(r"(?:^|(?<=[.;]\s))([A-Z][A-Za-z ,/\-‑]{3,60}?)(?: \([^)]{0,80}\))?:")

KEEP = re.compile(
    r"hypothes|claim|statement|direction|mechanis|causal pathway|biological pathways|"
    r"net effect|^prediction$", re.I)
DROP = re.compile(
    r"\btests?\b|testing|\bplans?\b|falsif|substudy|mediat|analytic|empiric|strategy|"
    r"opportunity|corollar", re.I)
DICT_KEYS = ("core_statement", "mechanistic_rationale")


def extract(raw: str) -> str:
    text = raw.strip()
    if text.startswith("{"):
        try:
            obj = ast.literal_eval(text)
            return " ".join(str(obj[k]).strip() for k in DICT_KEYS if obj.get(k))
        except Exception:
            parts = [m.group(1) for k in DICT_KEYS
                     for m in [re.search(rf"'{k}': '(.*?)', '", text, re.S)] if m]
            return " ".join(parts)

    heads = [(m.start(), m.group(1).strip()) for m in HEADER.finditer(text)]
    kept = []
    if not heads or heads[0][0] > 0:  # un-headed lead paragraph is the hypothesis statement
        kept.append(text[: heads[0][0] if heads else len(text)].strip())
    for i, (pos, name) in enumerate(heads):
        end = heads[i + 1][0] if i + 1 < len(heads) else len(text)
        if KEEP.search(name) and not DROP.search(name):
            kept.append(text[pos:end].strip())
    return " ".join(k for k in kept if k)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(REPO / "docs" / "agent"))
    p.add_argument("--model", default="gpt-5-mini")
    p.add_argument("--seed", default="seed_0")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    for f in sorted(Path(args.root).glob(f"*/{args.model}/ai_coscientist/{args.seed}/hypotheses.json")):
        data = json.loads(f.read_text())
        for fh in data["feature_hypotheses"]:
            for m in fh["mechanisms"]:
                raw = m.get("original_description", m["description"])
                out = extract(raw)
                if not out:
                    raise SystemExit(f"nothing extracted for {fh['feature_name']} in {f}")
                heads = [h for _, h in ((mm.start(), mm.group(1)) for mm in HEADER.finditer(raw))]
                kept = [h for h in heads if KEEP.search(h) and not DROP.search(h)]
                print(f"[{data['dataset']}] {fh['feature_name']}: {len(raw)} -> {len(out)} chars | kept {kept}")
                if args.dry_run:
                    print("    " + out + "\n")
                m["original_description"] = raw
                m["description"] = out
        data["display_note"] = (
            "description = hypothesis and mechanism sections copied verbatim from original_description "
            "(ALEX/baselines/extract_ai_coscientist_hypothesis.py; rule-based, no LLM)"
        )
        if not args.dry_run:
            f.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
