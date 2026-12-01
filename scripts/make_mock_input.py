"""Write a mock final-evaluation file from our TEST split, to rehearse the submission path.

Output (outputs/ is not tracked by git):
    outputs/mock/input.csv   Id, text, notes   UTF-8 with BOM; 500 Hindi + 500 Bengali comments, shuffled
    outputs/mock/gold.csv    Id, label, lang, empty_text   same rows, same order (for scripts/score_predictions.py)

What makes it awkward on purpose:
    - Ids of mixed forms: leading zeros (00042), long integers (12345678901234567890...), float-like (3e5),
      strings (abc-17), a leading space ( 58), negative (-9), decimal (12.0); a few duplicated Ids
    - 5 rows with empty or whitespace-only text (gold label None: there is nothing to classify)
    - a UTF-8 BOM and one extra column (notes)
Comments are sampled from the test split by language (lang column of Source A): without replacement when a
language has at least 500 test comments, otherwise all of them plus a sample with replacement. The text is the raw
YouTube comment (data/raw/youtube_comments.csv) when available, so prediction must apply the cleaning itself;
otherwise the Source A text.

Usage:
    python scripts/make_mock_input.py
    python scripts/make_mock_input.py --limit 40      # 20 + 20 rows, written to outputs/mock_limit/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from terralens.splits import read_ids  # noqa: E402

SEED = 42
SOURCE_A = ROOT / "data" / "processed" / "source_a.csv"
RAW = ROOT / "data" / "raw" / "youtube_comments.csv"
LANGS = ("hi", "bn")
EMPTY_TEXTS = ["", "   ", "\t", " ", ""]


def awkward_id(i: int) -> str:
    """Distinct, deliberately awkward Id strings (exact text matters)."""
    kind = i % 8
    if kind == 0:
        return f"{i:05d}"                       # leading zeros
    if kind == 1:
        return str(12345678901234567890 + i)    # longer than int64
    if kind == 2:
        return f"{i}e5"                         # looks like a float
    if kind == 3:
        return f"abc-{i}"                       # plain string
    if kind == 4:
        return f" {i}"                          # leading space
    if kind == 5:
        return f"-{i}"                          # negative number
    if kind == 6:
        return f"{i}.0"                         # decimal
    return str(i)


def sample_language(pool: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    if len(pool) == 0:
        raise SystemExit("no test comments for a language; cannot build the mock file")
    if len(pool) >= n:
        return pool.iloc[rng.choice(len(pool), n, replace=False)]
    extra = pool.iloc[rng.choice(len(pool), n - len(pool), replace=True)]
    return pd.concat([pool, extra])


def build(source_a: pd.DataFrame, test_ids: list[str], raw_text: dict[str, str], n_per_lang: int,
          n_empty: int = 5, n_dup: int = 4, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(input frame Id/text/notes, gold frame Id/label/lang/empty_text), same row order."""
    rng = np.random.default_rng(seed)
    test = source_a[source_a["id"].isin(set(test_ids))]
    parts = [sample_language(test[test["lang"] == lang], n_per_lang, rng) for lang in LANGS]
    rows = pd.concat(parts).reset_index(drop=True)
    rows = rows.iloc[rng.permutation(len(rows))].reset_index(drop=True)
    n = len(rows)
    text = [raw_text.get(i, t) for i, t in zip(rows["id"], rows["text"])]
    label = rows["label"].tolist()
    empty = np.zeros(n, dtype=bool)
    for k, pos in enumerate(rng.choice(n, min(n_empty, n), replace=False)):
        text[pos], label[pos], empty[pos] = EMPTY_TEXTS[k % len(EMPTY_TEXTS)], "None", True
    ids = [awkward_id(i) for i in range(n)]
    if n >= 2 * n_dup:
        picks = rng.choice(n, 2 * n_dup, replace=False)
        for src, dst in zip(picks[:n_dup], picks[n_dup:]):
            ids[dst] = ids[src]                  # duplicated Id, different comment
    notes = [f"row {k}" for k in range(n)]
    inp = pd.DataFrame({"Id": ids, "text": text, "notes": notes})
    gold = pd.DataFrame({"Id": ids, "label": label, "lang": rows["lang"].tolist(), "empty_text": empty.astype(int)})
    return inp, gold


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=None, help="default outputs/mock (outputs/mock_limit with --limit)")
    p.add_argument("--n-per-lang", type=int, default=500)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--limit", type=int, default=None, help="dry run: N rows in total (N/2 per language)")
    args = p.parse_args(argv)
    if args.limit:
        args.n_per_lang = max(1, args.limit // 2)
    if args.out_dir is None:
        args.out_dir = ROOT / "outputs" / ("mock_limit" if args.limit else "mock")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    a = pd.read_csv(SOURCE_A, dtype=str, keep_default_na=False)
    raw = {}
    if RAW.exists():
        r = pd.read_csv(RAW, dtype=str, keep_default_na=False)
        raw = dict(zip(r["id"], r["text"]))
    inp, gold = build(a, read_ids("test"), raw, args.n_per_lang, seed=args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    inp.to_csv(args.out_dir / "input.csv", index=False, encoding="utf-8-sig")
    gold.to_csv(args.out_dir / "gold.csv", index=False, encoding="utf-8")
    dup = int(inp["Id"].duplicated(keep=False).sum())
    print(f"wrote {args.out_dir / 'input.csv'} ({len(inp)} rows, BOM, columns {list(inp.columns)})")
    print(f"wrote {args.out_dir / 'gold.csv'}")
    print(f"  by language: {gold['lang'].value_counts().to_dict()}; gold labels: {gold['label'].value_counts().to_dict()}")
    print(f"  empty texts: {int(gold['empty_text'].sum())}; rows sharing an Id: {dup}; "
          f"text: {'raw YouTube comments' if raw else 'Source A (raw file not found)'}")


if __name__ == "__main__":
    main()
