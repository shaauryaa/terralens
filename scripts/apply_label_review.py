"""Turn a filled label-review sheet into training-label corrections.

Reads outputs/label_review/review_sheet.csv (made by scripts/make_label_review_sheet.py, filled by a human reviewer:
human_label = Favour / Against / None / unsure / empty) and writes:

    data/processed/label_corrections.csv   id, old, new, reviewer   - one row per changed label (not tracked by git)
    results/label_review.json              counts: reviewed, kept, changed, unsure, empty, changes by old -> new,
                                           per language and per group (key.csv), config and timestamp

A correction is a row whose human_label is a valid label different from current_label. Rows whose current_label no
longer matches data/processed/source_a.csv, and any test-split id, are refused (test labels never change).

Training uses the corrections through the recipe key ``label_corrections: data/processed/label_corrections.csv``
(terralens.recipes.apply_label_corrections): Source A TRAINING rows only, plus romanised copies of them; validation
and test labels are not changed.

Usage:
    python scripts/apply_label_review.py --reviewer shauryaa
    python scripts/apply_label_review.py --reviewer shauryaa --limit 20     # dry run: first 20 rows, writes nothing
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from terralens import LABELS  # noqa: E402
from terralens.splits import read_ids  # noqa: E402

SEED = 42
SHEET = ROOT / "outputs" / "label_review" / "review_sheet.csv"
SOURCE_A = ROOT / "data" / "processed" / "source_a.csv"
OUT_CSV = ROOT / "data" / "processed" / "label_corrections.csv"
OUT_JSON = ROOT / "results" / "label_review.json"
CANON = {lab.lower(): lab for lab in LABELS}


def normalise(value: str) -> str:
    """'' (not reviewed), 'unsure', or a label in LABELS; anything else raises."""
    v = str(value).strip()
    if not v:
        return ""
    low = v.lower()
    if low in CANON:
        return CANON[low]
    if low in ("unsure", "?"):
        return "unsure"
    raise ValueError(f"unknown human_label {value!r} (write Favour, Against, None or unsure)")


def corrections(sheet: pd.DataFrame, source_a: pd.DataFrame, test_ids: set[str], reviewer: str) -> tuple[pd.DataFrame, dict]:
    """(corrections frame id/old/new/reviewer, counts)."""
    sheet = sheet.copy()
    sheet["human"] = sheet["human_label"].map(normalise)
    bad_test = sorted(set(sheet["id"]) & test_ids)
    if bad_test:
        raise ValueError(f"{len(bad_test)} test-split ids in the sheet (e.g. {bad_test[0]}); test labels never change")
    gold = source_a.set_index("id")["label"]
    missing = sorted(set(sheet["id"]) - set(gold.index))
    if missing:
        raise ValueError(f"{len(missing)} sheet ids are not in source_a.csv (e.g. {missing[0]})")
    stale = sheet[sheet["id"].map(gold) != sheet["current_label"]]
    if len(stale):
        raise ValueError(f"{len(stale)} rows: current_label differs from source_a.csv (e.g. {stale['id'].iloc[0]}); "
                         "rebuild the sheet")
    valid = sheet["human"].isin(LABELS)
    changed = sheet[valid & (sheet["human"] != sheet["current_label"])]
    out = pd.DataFrame({"id": changed["id"].values, "old": changed["current_label"].values,
                        "new": changed["human"].values, "reviewer": reviewer})
    counts = {"rows": int(len(sheet)), "reviewed": int((sheet["human"] != "").sum()),
              "kept": int((valid & (sheet["human"] == sheet["current_label"])).sum()),
              "changed": int(len(out)), "unsure": int((sheet["human"] == "unsure").sum()),
              "empty": int((sheet["human"] == "").sum()),
              "changes": {f"{o}->{n}": int(c) for (o, n), c in out.groupby(["old", "new"]).size().items()}}
    return out, counts


def by_column(sheet: pd.DataFrame, out: pd.DataFrame, col: str) -> dict:
    if col not in sheet.columns:
        return {}
    changed = set(out["id"])
    res = {}
    for value, sub in sheet.groupby(col):
        human = sub["human_label"].map(normalise)
        res[str(value)] = {"rows": int(len(sub)), "reviewed": int((human != "").sum()),
                           "changed": int(sub["id"].isin(changed).sum())}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", type=Path, default=SHEET)
    ap.add_argument("--key", type=Path, default=None, help="default: key.csv next to the sheet (for per-group counts)")
    ap.add_argument("--source-a", type=Path, default=SOURCE_A)
    ap.add_argument("--reviewer", required=True, help="name or initials of the human reviewer")
    ap.add_argument("--out-csv", type=Path, default=OUT_CSV)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    ap.add_argument("--limit", type=int, default=None, help="dry run: first LIMIT rows, print only, write nothing")
    args = ap.parse_args(argv)

    sheet = pd.read_csv(args.sheet, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if args.limit:
        sheet = sheet.head(args.limit)
    source_a = pd.read_csv(args.source_a, dtype=str, keep_default_na=False)
    out, counts = corrections(sheet, source_a, set(read_ids("test")), args.reviewer)
    key_path = args.key or args.sheet.with_name("key.csv")
    full = sheet.merge(pd.read_csv(key_path, dtype=str, keep_default_na=False)[["id", "group"]], on="id", how="left") \
        if key_path.exists() else sheet
    payload = {"experiment_id": "label_review", "seed": SEED,
               "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "config": {"sheet": str(args.sheet.relative_to(ROOT)) if args.sheet.is_relative_to(ROOT)
                          else str(args.sheet), "reviewer": args.reviewer,
                          "corrections_file": "data/processed/label_corrections.csv",
                          "scope": "Source A training rows (CV pool) and their romanised copies; test never changed"},
               "counts": counts, "by_lang": by_column(full, out, "lang"), "by_group": by_column(full, out, "group")}
    print(json.dumps(payload["counts"], indent=1))
    if args.limit:
        print("dry run (--limit): nothing written")
        return 0
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False, encoding="utf-8")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(out)} corrections to {args.out_csv} and counts to {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
