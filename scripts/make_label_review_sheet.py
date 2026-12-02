"""Draw a human label-review sheet from the CV pool (train + val), to find likely label errors before retraining.

Items, in this order of priority:
    1. "disagree": pool comments where the mmBERT R5 out-of-fold prediction
       (results/predictions/cv/cv_mmbert_r5_fold*.csv) and the Qwen3-8B 5-shot out-of-fold prediction
       (cv_qwen3_8b_5shot_fold*.csv) agree with each other on a label different from the gold label. These are
       the likeliest label errors.
    2. "against": the other Against-labelled pool comments (the smallest class, where each error costs most).
The sheet is capped at --max-rows (default 260); group 2 is cut first. Rows are sorted Hindi first, then Bengali;
inside each language, group 1 comes before group 2, in a seeded random order.

The test split is NEVER drawn: only ids in data/splits/train_ids.txt and val_ids.txt are eligible, and test
labels never change.

Output (outputs/ is not tracked by git; the sheet holds comment text):
    outputs/label_review/review_sheet.csv  item, id, lang, text, current_label, human_label (empty), note (empty)
                                           no model predictions are shown
    outputs/label_review/key.csv           item, id, lang, script, group, fold   - NOT for the reviewer
    outputs/label_review/README.txt        instructions and the ten-rule guideline

After review, scripts/apply_label_review.py turns the filled sheet into data/processed/label_corrections.csv.

Usage:
    python scripts/make_label_review_sheet.py
    python scripts/make_label_review_sheet.py --limit 10     # 10 rows, written to outputs/label_review_limit/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from terralens import CLAIM  # noqa: E402
from terralens.splits import read_ids  # noqa: E402

SEED = 42
SOURCE_A = ROOT / "data" / "processed" / "source_a.csv"
PRED_DIR = ROOT / "results" / "predictions" / "cv"
OUT_DIR = ROOT / "outputs" / "label_review"
MODELS = ("cv_mmbert_r5", "cv_qwen3_8b_5shot")
LANG_ORDER = {"hi": 0, "bn": 1}
GROUP_ORDER = {"disagree": 0, "against": 1}

README = f"""TerraLens label review sheet
============================

Claim: "{CLAIM}"

review_sheet.csv lists comments from the TRAINING data whose current label may be wrong. For every row, read the
comment and write ONE word in the column human_label:

    Favour, Against, None   - the label you think is right (it may be the same as current_label)
    unsure                  - you cannot decide

Use the column note for anything short you want to add (optional). Decide what the WRITER of the comment believes
about the claim. Label the comment, not the video and not the topic. Rows left empty are treated as not reviewed.

Favour  - the writer agrees that climate change / global warming is real, serious, harmful or urgent, or worth
          acting on. Also: mocking or criticising people who deny it; worrying about heat, floods or melting
          glaciers AS SIGNS of climate change; calling for action BECAUSE of it.
Against - the writer denies it or says it is not a concern: a hoax, propaganda, scam, Western agenda or
          exaggeration; "it is natural, so nothing to worry about"; mocking people who worry about it.
None    - no position on the claim: off-topic, about the video, the anchor or the channel, greetings, spam,
          genuine questions, neutral facts, blame or politics with no view on how serious the problem is, or
          genuinely unclear.

The ten rules (annotation/guidelines.md)
 1. Target, not topic: mentioning weather or climate is not a stance ("it is very hot today" alone is None).
 2. Intended meaning wins: label sarcasm by what the writer means.
 3. Resolve negation: "climate change is not a lie" is Favour; "this is no crisis" is Against.
 4. Implicit stance counts if a reasonable reader would infer it.
 5. Blame without judgement ("it's all China's fault") is None.
 6. A genuine question is None; a rhetorical question with a clear lean gets that lean.
 7. Mixed comments: the dominant final position; if truly balanced, None.
 8. Praise for the video alone is None; praise plus agreement with the message is Favour.
 9. Native script, romanised and code-mixed comments follow the same rules.
10. If you are less than about 60% sure, choose None (or write unsure).

Save the file as CSV (UTF-8) with the same name and columns, and do not reorder or delete rows.
"""


def load_oof(pred_dir: Path, exp_id: str) -> pd.DataFrame:
    files = sorted(pred_dir.glob(f"{exp_id}_fold*.csv"))
    if not files:
        raise FileNotFoundError(f"no out-of-fold files {exp_id}_fold*.csv in {pred_dir}")
    df = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files], ignore_index=True)
    if df["id"].duplicated().any():
        raise ValueError(f"{exp_id}: an id appears in more than one fold file")
    return df[["id", "fold", "pred"]]


def select(source_a: pd.DataFrame, pool_ids: set[str], oof: dict[str, pd.DataFrame],
           max_rows: int = 260, seed: int = SEED) -> pd.DataFrame:
    """Pool rows to review with columns id, lang, script, text, label, group, fold; sorted, capped."""
    pool = source_a[source_a["id"].isin(pool_ids)].copy()
    first, *rest = MODELS
    preds = oof[first].rename(columns={"pred": f"pred_{first}"})
    for name in rest:
        preds = preds.merge(oof[name][["id", "pred"]].rename(columns={"pred": f"pred_{name}"}), on="id", how="inner")
    pool = pool.merge(preds, on="id", how="left")
    p0 = pool[f"pred_{first}"]
    wrong = p0.notna().to_numpy() & (p0 != pool["label"]).to_numpy()
    for name in rest:                                            # every model predicts the SAME other label
        wrong &= (pool[f"pred_{name}"] == p0).to_numpy()
    pool["group"] = np.where(wrong, "disagree", np.where(pool["label"] == "Against", "against", ""))
    rows = pool[pool["group"] != ""].copy()
    rng = np.random.default_rng(seed)
    rows["_r"] = rng.permutation(len(rows))
    rows["_g"] = rows["group"].map(GROUP_ORDER)
    rows = rows.sort_values(["_g", "_r"]).head(max_rows)        # cap: group 2 is cut first
    rows["_l"] = rows["lang"].map(LANG_ORDER).fillna(len(LANG_ORDER))
    rows = rows.sort_values(["_l", "_g", "_r"]).reset_index(drop=True)
    return rows[["id", "lang", "script", "text", "label", "group", "fold"]]


def build(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    items = [f"L{i + 1:03d}" for i in range(len(rows))]
    sheet = pd.DataFrame({"item": items, "id": rows["id"].values, "lang": rows["lang"].values,
                          "text": rows["text"].values, "current_label": rows["label"].values,
                          "human_label": "", "note": ""})
    key = pd.DataFrame({"item": items, "id": rows["id"].values, "lang": rows["lang"].values,
                        "script": rows["script"].values, "group": rows["group"].values, "fold": rows["fold"].values})
    return sheet, key


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-a", type=Path, default=SOURCE_A)
    ap.add_argument("--pred-dir", type=Path, default=PRED_DIR)
    ap.add_argument("--max-rows", type=int, default=260)
    ap.add_argument("--out-dir", type=Path, default=None, help="default outputs/label_review/")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--limit", type=int, default=None,
                    help="dry run: LIMIT rows in total, written to outputs/label_review_limit/")
    args = ap.parse_args(argv)

    out_dir = args.out_dir or (ROOT / "outputs" / ("label_review_limit" if args.limit else "label_review"))
    source_a = pd.read_csv(args.source_a, dtype=str, keep_default_na=False)
    pool_ids = set(read_ids("train")) | set(read_ids("val"))
    test_ids = set(read_ids("test"))
    oof = {name: load_oof(args.pred_dir, name) for name in MODELS}
    rows = select(source_a, pool_ids, oof, max_rows=args.limit or args.max_rows, seed=args.seed)
    if rows["id"].isin(test_ids).any():
        raise RuntimeError("a test-split comment was selected; refusing to write the sheet")
    sheet, key = build(rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(out_dir / "review_sheet.csv", index=False, encoding="utf-8-sig")
    key.to_csv(out_dir / "key.csv", index=False, encoding="utf-8")
    (out_dir / "README.txt").write_text(README, encoding="utf-8")

    print(f"wrote {len(sheet)} rows to {out_dir}")
    print(pd.crosstab(key["group"], key["lang"]).to_string())
    dis = rows[rows["group"] == "disagree"]
    print("disagree rows by current label:", dis["label"].value_counts().to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
