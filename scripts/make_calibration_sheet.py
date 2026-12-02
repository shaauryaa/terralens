"""Draw a blind human-calibration sheet from Source A, to check the quality of the LLM labels.

100 real YouTube comments (50 Hindi, 50 Bengali) are drawn with a fixed seed from ALL splits (train, val and test),
because the main purpose is to measure how well the LLM gold labels agree with a human rater. Against is
oversampled: per language the target is 10 Against, 15 Favour and 25 None (20 / 30 / 50 overall). When a language
has fewer Against comments than the target, all of them are taken and the shortfall is filled from None, then
Favour. Within each language-label cell the draw is uniform, so native, romanised and code-mixed scripts all appear.
The rows are shuffled.

Output (outputs/ is not tracked by git; the sheet holds comment text):
    outputs/calibration/calibration_sheet.csv  item, id, lang, text, human_label (empty)   - for the rater; no LLM
                                               or model labels (blind)
    outputs/calibration/key.csv                item, id, lang, script, split   - NOT for the rater; lets scores be
                                               reported on the test-split items only
    outputs/calibration/README.txt             instructions and class definitions in plain words

A second rater fills a copy; scripts/score_calibration.py reads columns human_label, human_label_1, human_label_2.

Usage:
    python scripts/make_calibration_sheet.py
    python scripts/make_calibration_sheet.py --limit 12     # 6 + 6 items, written to outputs/calibration_limit/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from terralens import CLAIM, LABELS  # noqa: E402
from terralens.splits import read_ids  # noqa: E402

SEED = 42
SOURCE_A = ROOT / "data" / "processed" / "source_a.csv"
OUT_DIR = ROOT / "outputs" / "calibration"
LANGS = ("hi", "bn")
# share of each label in a language's quota (Against oversampled relative to the data)
SHARES = {"Against": 0.2, "Favour": 0.3, "None": 0.5}
FILL_ORDER = ("None", "Favour", "Against")

README = f"""TerraLens human calibration sheet
=================================

Claim: "{CLAIM}"

For every row of calibration_sheet.csv, read the comment and write ONE label in the column human_label:
Favour, Against or None. Decide what the WRITER of the comment believes about the claim. Label the comment,
not the video and not the topic. Do not look anything up and do not discuss items with another rater.

Favour  - the writer agrees that climate change / global warming is real, serious, harmful or urgent, or worth
          acting on. Also: mocking or criticising people who deny it; worrying about heat, floods or melting
          glaciers AS SIGNS of climate change; calling for action (plant trees, cut pollution) BECAUSE of it.

Against - the writer denies it or says it is not a concern: a hoax, propaganda, scam, Western agenda or
          exaggeration; "it is natural / it always happened, so nothing to worry about"; "other issues matter,
          climate does not"; mocking people who worry about it.

None    - the writer takes no position on the claim: off-topic, about the video, the anchor or the channel,
          greetings, spam, genuine questions, neutral facts with no judgement, blame or politics with no view on
          how serious the problem is, or genuinely unclear.

Rules of thumb
 1. Mentioning weather or climate is not enough ("it is very hot today" alone is None).
 2. Sarcasm: label what the writer means, not the literal words.
 3. Watch negation: "climate change is not a lie" is Favour; "this is no crisis" is Against.
 4. Implicit stance counts if a reasonable reader would infer it.
 5. Blame without judgement ("it's all China's fault") is None.
 6. A genuine question is None; a rhetorical question with a clear lean gets that lean.
 7. Mixed comments: label the final, dominant position; if truly balanced, None.
 8. Praise for the video alone is None; praise plus agreement with the message is Favour.
 9. Native script, romanised and code-mixed comments follow the same rules.
10. If you are less than about 60% sure, choose None.

Save the file as CSV (UTF-8). If two people rate, each fills their own copy; rename the column to human_label_1
or human_label_2, or keep human_label in separate files.
"""


def quotas(n_per_lang: int, available: dict[str, int]) -> dict[str, int]:
    """Items per label for one language: target shares, capped by availability, shortfall refilled."""
    want = {lab: int(round(n_per_lang * SHARES[lab])) for lab in LABELS}
    want["None"] += n_per_lang - sum(want.values())          # rounding remainder goes to None
    take = {lab: min(want[lab], available.get(lab, 0)) for lab in LABELS}
    short = n_per_lang - sum(take.values())
    for lab in FILL_ORDER:
        if short <= 0:
            break
        extra = min(short, available.get(lab, 0) - take[lab])
        take[lab] += extra
        short -= extra
    return take


def build(source_a: pd.DataFrame, split_of: dict[str, str], n_per_lang: int = 50,
          seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(sheet, key): same items, same order. Only comments that belong to a split are eligible."""
    rng = np.random.default_rng(seed)
    pool = source_a[source_a["id"].isin(split_of.keys())]
    parts = []
    for lang in LANGS:
        sub = pool[pool["lang"] == lang]
        take = quotas(n_per_lang, sub["label"].value_counts().to_dict())
        for lab in LABELS:
            cell = sub[sub["label"] == lab]
            if take[lab]:
                parts.append(cell.iloc[np.sort(rng.choice(len(cell), take[lab], replace=False))])
    rows = pd.concat(parts).reset_index(drop=True)
    rows = rows.iloc[rng.permutation(len(rows))].reset_index(drop=True)
    items = [f"C{i + 1:03d}" for i in range(len(rows))]
    sheet = pd.DataFrame({"item": items, "id": rows["id"].values, "lang": rows["lang"].values,
                          "text": rows["text"].values, "human_label": ""})
    key = pd.DataFrame({"item": items, "id": rows["id"].values, "lang": rows["lang"].values,
                        "script": rows["script"].values, "split": rows["id"].map(split_of).values})
    return sheet, key


def split_map(split_dir: Path | None = None) -> dict[str, str]:
    out = {}
    for name in ("train", "val", "test"):
        ids = read_ids(name) if split_dir is None else read_ids(name, split_dir)
        out.update({i: name for i in ids})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-a", type=Path, default=SOURCE_A)
    ap.add_argument("--n-per-lang", type=int, default=50)
    ap.add_argument("--out-dir", type=Path, default=None, help="default outputs/calibration/")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--limit", type=int, default=None,
                    help="dry run: LIMIT items in total (half per language), written to outputs/calibration_limit/")
    args = ap.parse_args(argv)

    n_per_lang = max(1, args.limit // 2) if args.limit else args.n_per_lang
    out_dir = args.out_dir or (ROOT / "outputs" / "calibration_limit" if args.limit else OUT_DIR)
    source_a = pd.read_csv(args.source_a, dtype=str, keep_default_na=False)
    sheet, key = build(source_a, split_map(), n_per_lang=n_per_lang, seed=args.seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(out_dir / "calibration_sheet.csv", index=False, encoding="utf-8-sig")
    key.to_csv(out_dir / "key.csv", index=False, encoding="utf-8")
    (out_dir / "README.txt").write_text(README, encoding="utf-8")

    labels = source_a.set_index("id").loc[key["id"], "label"].values
    print(f"wrote {len(sheet)} items to {out_dir}")
    print(pd.crosstab(pd.Series(key["lang"].values, name="lang"), pd.Series(labels, name="llm_label")).to_string())
    print("splits:", key["split"].value_counts().to_dict(), "| scripts:", key["script"].value_counts().to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
