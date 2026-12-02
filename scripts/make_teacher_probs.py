"""Build the distillation teacher file from a prompted LLM's out-of-fold CV predictions.

Reads results/predictions/cv/<exp_id>_fold*.csv (one row per CV-pool comment, written by
terralens.models.llm_prompt --cv-folds) and writes data/teacher/<exp_id>_oof.csv with columns
id, prob_Favour, prob_Against, prob_None (comment ids and probabilities only, no text, no labels).
Checks: every id appears once, every CV-pool id (data/splits/cv_folds.csv) is covered, probabilities are valid.

The prompted model is never trained, so its out-of-fold probability for a comment does not depend on that comment's
label; a student trained on folds != K never sees fold K's rows, so fold K stays a clean validation fold.

Test rows for a final fit on all labelled comments (``--test-from``): the same prompted model's predictions on the
test split from a fixed-split run (few-shot examples from the train split only, the gold column is ignored), turned
into one-hot probabilities and appended; every test id must appear once and no test id may be in the CV pool. Written
to a separate file so the CV teacher file stays unchanged.

Usage:
    python scripts/make_teacher_probs.py                                  # cv_qwen3_8b_5shot
    python scripts/make_teacher_probs.py --test-from results/predictions/e1_qwen3_8b_5shot_test.csv \
        --out data/teacher/qwen3_8b_5shot_pool_and_test.csv              # pool OOF + test, for a final fit
    python scripts/make_teacher_probs.py --exp-id cv_qwen3_8b_0shot
    python scripts/make_teacher_probs.py --limit 20                       # dry run: outputs/dryrun/teacher/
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

SEED = 42  # no randomness; kept for the script convention
COLS = [f"prob_{lab}" for lab in LABELS]


def build_teacher(pred_files: list[Path], pool_ids: set[str] | None = None) -> pd.DataFrame:
    if not pred_files:
        raise SystemExit("no prediction files found")
    df = pd.concat([pd.read_csv(f, dtype={"id": str}, keep_default_na=False) for f in pred_files],
                   ignore_index=True)
    missing = [c for c in ["id", *COLS] if c not in df.columns]
    if missing:
        raise SystemExit(f"prediction files lack columns {missing}")
    if df["id"].duplicated().any():
        raise SystemExit(f"duplicated ids across folds, e.g. {df.loc[df['id'].duplicated(), 'id'].iloc[0]!r}")
    p = df[COLS].astype(float).to_numpy()
    s = p.sum(axis=1)
    if np.isnan(p).any() or (p < 0).any() or (s <= 0).any():
        raise SystemExit("invalid probabilities in the prediction files")
    out = pd.DataFrame({"id": df["id"]})
    out[COLS] = np.round(p / s[:, None], 6)
    if pool_ids is not None:
        lacking = pool_ids - set(out["id"])
        extra = set(out["id"]) - pool_ids
        if lacking or extra:
            raise SystemExit(f"teacher ids do not match the CV pool: {len(lacking)} missing, {len(extra)} unknown")
    return out


def teacher_from_predictions(pred_file: Path, test_ids: set[str], pool_ids: set[str]) -> pd.DataFrame:
    """One-hot teacher rows from a prediction file (columns id, pred) covering exactly the test split."""
    df = pd.read_csv(pred_file, dtype={"id": str}, keep_default_na=False)
    if not {"id", "pred"} <= set(df.columns):
        raise SystemExit(f"{pred_file} lacks the columns id, pred")
    if df["id"].duplicated().any():
        raise SystemExit(f"duplicated ids in {pred_file}")
    if set(df["id"]) != test_ids:
        raise SystemExit(f"{pred_file} does not cover exactly the test split "
                         f"({len(test_ids - set(df['id']))} missing, {len(set(df['id']) - test_ids)} unknown)")
    if set(df["id"]) & pool_ids:
        raise SystemExit("a test id is also in the CV pool")
    bad = sorted(set(df["pred"]) - set(LABELS))
    if bad:
        raise SystemExit(f"unknown predicted labels {bad} in {pred_file}")
    out = pd.DataFrame({"id": df["id"]})
    for lab in LABELS:
        out[f"prob_{lab}"] = (df["pred"] == lab).astype(float)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp-id", default="cv_qwen3_8b_5shot")
    ap.add_argument("--pred-dir", default="results/predictions/cv")
    ap.add_argument("--cv-folds", default="data/splits/cv_folds.csv")
    ap.add_argument("--out", default=None, help="default data/teacher/<exp_id>_oof.csv")
    ap.add_argument("--test-from", default=None,
                    help="also add one-hot test rows from this fixed-split prediction file (id, pred columns)")
    ap.add_argument("--test-ids", default="data/splits/test_ids.txt")
    ap.add_argument("--limit", type=int, default=None, help="dry run: first N rows, written to outputs/dryrun/")
    args = ap.parse_args(argv)

    files = sorted((ROOT / args.pred_dir).glob(f"{args.exp_id}_fold[0-9].csv"))
    folds = pd.read_csv(ROOT / args.cv_folds, dtype={"id": str}, keep_default_na=False)
    out = build_teacher(files, None if args.limit else set(folds["id"]))
    if args.test_from:
        test_ids = set((ROOT / args.test_ids).read_text(encoding="utf-8").split())
        extra = teacher_from_predictions(ROOT / args.test_from, test_ids, set(folds["id"]))
        print(f"test rows from {args.test_from}: {len(extra)}")
        out = pd.concat([out, extra], ignore_index=True)
    if args.limit:
        out = out.head(args.limit)
        path = ROOT / "outputs" / "dryrun" / "teacher" / f"{args.exp_id}_oof.csv"
    else:
        path = ROOT / (args.out or f"data/teacher/{args.exp_id}_oof.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, lineterminator="\n")
    mix = out[COLS].to_numpy().argmax(axis=1)
    counts = {lab: int((mix == i).sum()) for i, lab in enumerate(LABELS)}
    print(f"{len(files)} fold files -> {len(out)} rows -> {path.relative_to(ROOT).as_posix()}; argmax mix {counts}")


if __name__ == "__main__":
    main()
