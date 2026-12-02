"""Cohen's kappa of each LLM annotator against the human-labelled ClimateStance gold items.

`results/llm_gold_check.json` (written by scripts/aggregate_labels.py) stores accuracy, Macro F1 and a
confusion matrix (rows = human gold, columns = annotator) per annotator and subset, but no kappa. This
script computes Cohen's kappa from those stored matrices and writes `results/llm_gold_kappa.json`.

Usage:
    python scripts/gold_check_kappa.py
    python scripts/gold_check_kappa.py --limit 1      # dry run: first annotator only, prints, writes nothing
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 42  # no randomness here; recorded for the results-file convention


def kappa_from_confusion(matrix: list[list[int]]) -> float | None:
    """Cohen's kappa from a square confusion matrix. None if undefined (n = 0 or expected agreement = 1)."""
    n = sum(sum(row) for row in matrix)
    if n == 0:
        return None
    k = len(matrix)
    observed = sum(matrix[i][i] for i in range(k)) / n
    row_tot = [sum(matrix[i]) for i in range(k)]
    col_tot = [sum(matrix[i][j] for i in range(k)) for j in range(k)]
    expected = sum(row_tot[i] * col_tot[i] for i in range(k)) / (n * n)
    if expected >= 1.0:
        return None
    return round((observed - expected) / (1.0 - expected), 4)


def compute(gold_check: dict, limit: int | None = None) -> dict:
    out: dict = {}
    for i, (annotator, subsets) in enumerate(gold_check["annotators"].items()):
        if limit is not None and i >= limit:
            break
        rows = {}
        for subset, rec in subsets.items():
            if not isinstance(rec, dict) or "confusion_matrix" not in rec:
                continue
            m = rec["confusion_matrix"]["matrix"]
            rows[subset] = {"n": rec.get("n"), "cohen_kappa": kappa_from_confusion(m),
                            "accuracy": rec.get("accuracy")}
        out[annotator] = rows
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(ROOT / "results" / "llm_gold_check.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "llm_gold_kappa.json"))
    ap.add_argument("--limit", type=int, default=None, help="dry run on the first N annotators; writes nothing")
    args = ap.parse_args(argv)

    gold = json.loads(Path(args.input).read_text(encoding="utf-8"))
    kappas = compute(gold, args.limit)
    print(json.dumps(kappas, indent=2))
    if args.limit is not None:
        return 0
    record = {
        "experiment_id": "llm_gold_kappa",
        "script": "scripts/gold_check_kappa.py",
        "seed": SEED,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {"input": "results/llm_gold_check.json"},
        "gold": gold.get("gold"),
        "note": ("Cohen's kappa of each LLM annotator against human gold labels, computed from the stored "
                 "confusion matrices (rows gold, columns annotator). 'hi'/'bn' are Hindi/Bengali "
                 "translations of English gold items, not native comments; 'en_direct' has a single gold "
                 "class, so its kappa is not informative."),
        "kappa": kappas,
    }
    Path(args.out).write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
