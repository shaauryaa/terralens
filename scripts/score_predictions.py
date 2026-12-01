"""Score a prediction file (Id,label) against a gold file (Id,label[,lang]).

Rows are matched by position after checking that both files have the same Id sequence (Ids may repeat, as in
the mock file). If the sequences differ and Ids are unique in both files, rows are matched by Id instead.
Prints Macro F1 (primary), Against F1, accuracy, per-class precision / recall / F1, the confusion matrix and, if
the gold file has a ``lang`` column, per-language Macro F1. Metrics come from ``terralens.evaluate``.

Usage:
    python scripts/score_predictions.py --pred output_11.csv --gold outputs/mock/gold.csv
    python scripts/score_predictions.py --pred output_11.csv --gold outputs/mock/gold.csv --limit 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from terralens import LABELS  # noqa: E402
from terralens.evaluate import evaluate, format_report  # noqa: E402

SEED = 42  # no randomness; kept for the script convention


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False, na_filter=False, index_col=False)
    df.columns = [str(c).strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}
    for need in ("id", "label"):
        if need not in lower:
            raise SystemExit(f"{path}: no '{need}' column (found {list(df.columns)})")
    return df.rename(columns={lower["id"]: "Id", lower["label"]: "label"})


def align(pred: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    """Gold frame with a ``pred`` column."""
    if pred["Id"].tolist() == gold["Id"].tolist():
        return gold.assign(pred=pred["label"].tolist())
    if pred["Id"].is_unique and gold["Id"].is_unique and set(pred["Id"]) == set(gold["Id"]):
        return gold.assign(pred=gold["Id"].map(dict(zip(pred["Id"], pred["label"]))).tolist())
    raise SystemExit("prediction and gold Ids differ (order or values) and cannot be matched by unique Id")


def score(pred: pd.DataFrame, gold: pd.DataFrame) -> dict:
    df = align(pred, gold)
    bad = sorted(set(df["pred"]) - set(LABELS))
    if bad:
        raise SystemExit(f"prediction labels outside {LABELS}: {bad}")
    groups = df["lang"].tolist() if "lang" in df.columns else None
    res = evaluate(df["label"].tolist(), df["pred"].tolist(), groups=groups)
    res["accuracy"] = float(np.mean(df["label"].to_numpy() == df["pred"].to_numpy()))
    res["n"] = len(df)
    return res


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", type=Path, required=True)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--limit", type=int, default=None, help="score only the first N rows of both files")
    args = p.parse_args(argv)
    pred, gold = _read(args.pred), _read(args.gold)
    if args.limit:
        pred, gold = pred.head(args.limit), gold.head(args.limit)
    res = score(pred, gold)
    print(f"n = {res['n']}")
    print(f"Accuracy:   {res['accuracy']:.4f}")
    print(format_report(res))


if __name__ == "__main__":
    main()
