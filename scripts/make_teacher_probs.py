"""Build the distillation teacher file from a prompted LLM's out-of-fold CV predictions.

Reads results/predictions/cv/<exp_id>_fold*.csv (one row per CV-pool comment, written by
terralens.models.llm_prompt --cv-folds) and writes data/teacher/<exp_id>_oof.csv with columns
id, prob_Favour, prob_Against, prob_None (comment ids and probabilities only, no text, no labels).
Checks: every id appears once, every CV-pool id (data/splits/cv_folds.csv) is covered, probabilities are valid.

The prompted model is never trained, so its out-of-fold probability for a comment does not depend on that comment's
label; a student trained on folds != K never sees fold K's rows, so fold K stays a clean validation fold.

Usage:
    python scripts/make_teacher_probs.py                                  # cv_qwen3_8b_5shot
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


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp-id", default="cv_qwen3_8b_5shot")
    ap.add_argument("--pred-dir", default="results/predictions/cv")
    ap.add_argument("--cv-folds", default="data/splits/cv_folds.csv")
    ap.add_argument("--out", default=None, help="default data/teacher/<exp_id>_oof.csv")
    ap.add_argument("--limit", type=int, default=None, help="dry run: first N rows, written to outputs/dryrun/")
    args = ap.parse_args(argv)

    files = sorted((ROOT / args.pred_dir).glob(f"{args.exp_id}_fold[0-9].csv"))
    folds = pd.read_csv(ROOT / args.cv_folds, dtype={"id": str}, keep_default_na=False)
    out = build_teacher(files, None if args.limit else set(folds["id"]))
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
