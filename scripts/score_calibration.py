"""Score a filled human-calibration sheet: LLM gold labels and model predictions against each human rater.

Reads the sheet written by scripts/make_calibration_sheet.py after a rater filled it. Rater columns are
human_label, human_label_1, human_label_2, ... (several sheets may be given; they are joined on item). Labels are
matched case-insensitively; F / A / N are accepted; blank cells are skipped (the item counts as unrated for that
rater). For each rater it reports Cohen's kappa, accuracy and Macro F1 of
    - the LLM gold labels (label column of data/processed/source_a.csv), and
    - each model prediction file given with --pred NAME=PATH (a CSV with id or Id, and pred or label columns,
      e.g. results/predictions/<exp>_*.csv or out-of-fold predictions of the selected system),
on all rated items and on the test-split items only (split from key.csv). With two or more raters it also
reports inter-rater Cohen's kappa. Result: results/human_calibration.json (no comment text).

Usage:
    python scripts/score_calibration.py --sheet outputs/calibration/calibration_sheet.csv
    python scripts/score_calibration.py --sheet rater1.csv rater2.csv --pred selected=results/predictions/x_oof.csv
    python scripts/score_calibration.py --sheet outputs/calibration/calibration_sheet.csv --limit 20   # dry run,
        prints only, writes nothing
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from terralens import LABELS  # noqa: E402
from terralens.evaluate import macro_f1  # noqa: E402
from terralens.reporting import write_result  # noqa: E402

SEED = 42  # no randomness here; kept for the results file convention
SOURCE_A = ROOT / "data" / "processed" / "source_a.csv"
KEY = ROOT / "outputs" / "calibration" / "key.csv"
EXP_ID = "human_calibration"
ALIASES = {"favour": "Favour", "favor": "Favour", "f": "Favour", "against": "Against", "a": "Against",
           "none": "None", "n": "None", "neutral": "None"}


def normalise_label(value) -> str | None:
    """Canonical label, None for a blank cell; raises on anything else so typos are not silently dropped."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    key = text.lower()
    if key not in ALIASES:
        raise ValueError(f"unknown label {text!r}; use Favour, Against or None")
    return ALIASES[key]


def rater_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c == "human_label" or c.startswith("human_label_")]


def read_sheets(paths: list[Path]) -> pd.DataFrame:
    """item, id + one column per rater (rater_1, rater_2, ...), labels normalised."""
    merged = None
    n = 0
    for path in paths:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        cols = rater_columns(df)
        if not cols:
            raise SystemExit(f"{path}: no human_label column")
        part = df[["item", "id"]].copy()
        for col in cols:
            n += 1
            part[f"rater_{n}"] = df[col].map(normalise_label)
        merged = part if merged is None else merged.merge(part.drop(columns="id"), on="item", how="outer")
    return merged


def kappa(a, b) -> float | None:
    """Cohen's kappa over the three labels; None when it is undefined (a single label on both sides)."""
    if len(a) == 0 or len(set(a) | set(b)) < 2:
        return None
    return round(float(cohen_kappa_score(a, b, labels=LABELS)), 4)


def agreement(human: pd.Series, other: pd.Series) -> dict:
    mask = human.notna() & other.notna()
    h, o = human[mask].tolist(), other[mask].tolist()
    if not h:
        return {"n": 0, "cohen_kappa": None, "accuracy": None, "macro_f1": None}
    return {"n": len(h), "cohen_kappa": kappa(h, o),
            "accuracy": round(sum(x == y for x, y in zip(h, o)) / len(h), 4),
            "macro_f1": round(macro_f1(h, o), 4)}


def read_pred(path: Path) -> dict[str, str]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    id_col = "id" if "id" in df else "Id"
    lab_col = "pred" if "pred" in df else "label"
    if id_col not in df or lab_col not in df:
        raise SystemExit(f"{path}: needs an id (or Id) column and a pred (or label) column")
    return dict(zip(df[id_col], df[lab_col]))


def score(table: pd.DataFrame, systems: dict[str, str]) -> dict:
    """table: item, id, split, rater_* columns and one column per system. Returns the results payload body."""
    raters = [c for c in table.columns if c.startswith("rater_")]
    subsets = {"all": table, "test_split": table[table["split"] == "test"]}
    out = {}
    for name, sub in subsets.items():
        block = {"n_items": int(len(sub)),
                 "n_rated": {r: int(sub[r].notna().sum()) for r in raters}}
        block["vs_human"] = {r: {s: agreement(sub[r], sub[s]) for s in systems} for r in raters}
        if len(raters) >= 2:
            block["inter_rater"] = {f"{a}_vs_{b}": agreement(sub[a], sub[b])
                                    for a, b in itertools.combinations(raters, 2)}
        out[name] = block
    return {"raters": raters, "systems": systems, "subsets": out}


def build_table(sheet: pd.DataFrame, key: pd.DataFrame, gold: dict[str, str],
                preds: dict[str, dict[str, str]]) -> pd.DataFrame:
    table = sheet.merge(key[["item", "split", "lang", "script"]], on="item", how="left")
    table["llm_gold"] = table["id"].map(gold)
    for name, mapping in preds.items():
        table[name] = table["id"].map(mapping).map(lambda v: normalise_label(v) if isinstance(v, str) else None)
    return table


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", type=Path, nargs="+", required=True, help="filled sheet(s)")
    ap.add_argument("--key", type=Path, default=KEY)
    ap.add_argument("--source-a", type=Path, default=SOURCE_A)
    ap.add_argument("--pred", action="append", default=[], metavar="NAME=PATH",
                    help="model predictions to score against the raters (repeatable)")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--limit", type=int, default=None, help="dry run: first LIMIT items, print only")
    args = ap.parse_args(argv)

    sheet = read_sheets(args.sheet)
    if args.limit:
        sheet = sheet.sort_values("item").head(args.limit)
    key = pd.read_csv(args.key, dtype=str, keep_default_na=False)
    source_a = pd.read_csv(args.source_a, dtype=str, keep_default_na=False)
    gold = dict(zip(source_a["id"], source_a["label"]))
    preds, systems = {}, {"llm_gold": str(args.source_a.relative_to(ROOT) if args.source_a.is_relative_to(ROOT)
                                          else args.source_a)}
    for spec in args.pred:
        name, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"--pred needs NAME=PATH, got {spec!r}")
        preds[name] = read_pred(Path(path))
        systems[name] = path
    table = build_table(sheet, key, gold, preds)
    body = score(table, systems)

    for subset, block in body["subsets"].items():
        print(f"[{subset}] items={block['n_items']} rated={block['n_rated']}")
        for rater, res in block["vs_human"].items():
            for system, m in res.items():
                print(f"  {rater} vs {system}: n={m['n']} kappa={m['cohen_kappa']} acc={m['accuracy']}")
        for pair, m in block.get("inter_rater", {}).items():
            print(f"  {pair}: n={m['n']} kappa={m['cohen_kappa']} acc={m['accuracy']}")
    if args.limit:
        print("dry run (--limit): nothing written")
        return 0
    path = write_result(EXP_ID, {"kind": "human_calibration", "seed": SEED,
                                 "config": {"sheets": [p.name for p in args.sheet], "key": args.key.name}, **body},
                        results_dir=args.results_dir)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
