"""Assign every comment of the train + val pool to one of 5 video-grouped CV folds (run once, then never change).

Pool: Source A comments listed in data/splits/train_ids.txt and val_ids.txt (3,287 comments, 54 videos). The test
split (test_ids.txt) is NOT part of the pool and is never used in CV.

StratifiedGroupKFold(5) with group = video_id and stratification on label x language. Seeds 42..61 are tried in
order and the first seed is kept where every fold has
    - both languages (hi, bn),
    - at least ``--min-against`` (10) Against comments,
    - at least one Bengali video with an Against comment, when the pool has at least 5 such videos (otherwise this
      rule cannot hold for every fold and is reported as relaxed).
Every seed tried is logged.

Outputs
    data/splits/cv_folds.csv   id, video_id, lang, label, fold   (ids and labels only, no comment text)
    results/cv_folds.json      seed, rule, seeds tried, counts per fold x label x language

Usage:
    python scripts/make_cv_folds.py
    python scripts/make_cv_folds.py --limit 800      # dry run on the first 800 pool rows, writes nothing
    python scripts/make_cv_folds.py --force          # overwrite existing folds (they are meant to stay fixed)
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

from terralens.cv import (MIN_AGAINST, N_FOLDS, SEEDS, assign_cv_folds, bengali_against_videos,  # noqa: E402
                          check_folds, choose_cv_seed, fold_counts)
from terralens.splits import read_ids  # noqa: E402

SOURCE_A = ROOT / "data" / "processed" / "source_a.csv"
OUT_CSV = ROOT / "data" / "splits" / "cv_folds.csv"
RESULTS_JSON = ROOT / "results" / "cv_folds.json"


def load_pool(source: Path = SOURCE_A, split_dir: Path | None = None) -> pd.DataFrame:
    """Source A rows in train + val (in Source A file order). Raises if a test id would enter the pool."""
    kw = {} if split_dir is None else {"split_dir": split_dir}
    pool_ids = set(read_ids("train", **kw)) | set(read_ids("val", **kw))
    test_ids = set(read_ids("test", **kw))
    if pool_ids & test_ids:
        raise SystemExit("train/val and test id lists overlap")
    df = pd.read_csv(source, dtype=str, keep_default_na=False)
    pool = df[df["id"].isin(pool_ids)].reset_index(drop=True)
    if (pool["video_id"] == "").any():
        raise SystemExit("every pool row needs a video_id")
    return pool[["id", "video_id", "lang", "label"]]


def build(pool: pd.DataFrame, min_against: int = MIN_AGAINST,
          bengali_rule: bool = True) -> tuple[int, pd.DataFrame, list, dict]:
    seed, fold, tried = choose_cv_seed(pool, SEEDS, min_against, N_FOLDS, bengali_rule)
    if seed is None:
        raise SystemExit(f"no seed in {SEEDS.start}-{SEEDS.stop - 1} satisfies the fold rules: {tried}")
    out = pool.copy()
    out["fold"] = fold
    _, info = check_folds(pool, fold, min_against, N_FOLDS, bengali_rule)
    return seed, out, tried, info


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, default=SOURCE_A)
    p.add_argument("--min-against", type=int, default=MIN_AGAINST)
    p.add_argument("--limit", type=int, default=None, help="dry run on the first N pool rows; writes nothing")
    p.add_argument("--force", action="store_true", help="overwrite existing fold file")
    args = p.parse_args(argv)

    pool = load_pool(args.source)
    if args.limit:
        pool = pool.head(args.limit).reset_index(drop=True)
    min_against = args.min_against if not args.limit else 0
    n_bn_vids = bengali_against_videos(pool)
    if args.limit:  # a subset rarely meets the rules: show the seed-42 assignment instead of stopping
        seed, fold, tried = choose_cv_seed(pool, SEEDS, 0, N_FOLDS, bengali_rule=False)
        if seed is None:
            print("dry run: no seed meets the rules on this subset; showing seed 42")
            seed, fold = SEEDS.start, assign_cv_folds(pool, SEEDS.start)
        out = pool.assign(fold=fold)
    else:
        seed, out, tried, info = build(pool, min_against)
    for t in tried:
        print(f"seed {t['seed']}: ok={t['ok']} against/fold={t['against_per_fold']} "
              f"bn-against videos/fold={t['bn_against_videos_per_fold']}")
    counts = fold_counts(pool, out["fold"].to_numpy())
    print(f"chosen seed: {seed}; pool {len(pool)} comments, {pool['video_id'].nunique()} videos, "
          f"{n_bn_vids} Bengali videos with Against")
    for k, c in counts.items():
        print(f"  fold {k}: n={c['n']} videos={c['videos']} label={c['label']} hi={c['by_lang']['hi']} "
              f"bn={c['by_lang']['bn']} bn-against videos={c['bn_against_videos']}")
    if args.limit:
        print("Dry run: nothing written.")
        return
    if OUT_CSV.exists() and not args.force:
        raise SystemExit(f"{OUT_CSV.relative_to(ROOT)} already exists; folds are fixed. Use --force to redo.")
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out[["id", "video_id", "lang", "label", "fold"]].to_csv(OUT_CSV, index=False, encoding="utf-8")
    rule = (f"StratifiedGroupKFold(n_splits={N_FOLDS}, shuffle=True, random_state=seed), group=video_id, "
            f"stratify=label x lang; first seed in {SEEDS.start}-{SEEDS.stop - 1} where every fold has both languages, "
            f">= {args.min_against} Against, and >= 1 Bengali video with Against (required only when the pool has "
            f">= {N_FOLDS} such videos)")
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps({
        "experiment_id": "cv_folds", "script": "scripts/make_cv_folds.py",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": seed,
        "config": {"n_folds": N_FOLDS, "min_against": args.min_against, "seeds_allowed": [SEEDS.start, SEEDS.stop - 1],
                   "group": "video_id", "stratify": "label x lang", "pool": "train_ids.txt + val_ids.txt",
                   "test_used": False},
        "rule": rule, "bengali_rule_applied": n_bn_vids >= N_FOLDS,
        "pool": {"n": len(pool), "videos": int(pool["video_id"].nunique()),
                 "bn_against_videos": n_bn_vids,
                 "label": {k: int(v) for k, v in pool["label"].value_counts().items()}},
        "seeds_tried": tried, "folds": counts,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_CSV.relative_to(ROOT).as_posix()} and {RESULTS_JSON.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
