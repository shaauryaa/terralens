"""Training rows and class mix of every data recipe in every CV fold (CPU only, no model is loaded).

For each config and fold the exact training data of ``terralens.models.encoder --fold K`` is built (leakage guards,
then the recipe) and counted: Source A rows, extra rows by label and by source_dataset, the class mix of the main
stage and of stage 1 (two-stage recipes), the loss class weights of the main stage, and how many rows each guard removed.

Output: results/cv/recipe_stats.json (with --limit: outputs/dryrun/cv/recipe_stats.json)

Usage:
    python scripts/recipe_stats.py                                    # configs/cv_mmbert_r*.yaml, all folds
    python scripts/recipe_stats.py --configs configs/cv_mmbert_r1.yaml --folds 0
    python scripts/recipe_stats.py --limit 300 --folds 0              # dry run: 300 extra rows per file
"""

from __future__ import annotations

import argparse
import os
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from terralens import LABELS  # noqa: E402
from terralens.cv import load_cv_pool  # noqa: E402
from terralens.models.encoder import class_weights, load_config  # noqa: E402
from terralens.recipes import build_training_data, class_weight_labels, guard_extra, load_extra, mix  # noqa: E402

SEED = 42


def stats_for(cfgs: list[dict], pool: pd.DataFrame, folds: list[int], limit: int | None = None) -> dict:
    out = {}
    cache: dict = {}
    for fold in folds:
        val = pool[pool["fold"] == fold].drop(columns="fold").reset_index(drop=True)
        a_train = pool[pool["fold"] != fold].drop(columns="fold").reset_index(drop=True)
        for cfg in cfgs:
            key = tuple(cfg.get("extra_train") or [])
            guarded = None
            if key:
                if (key, fold) not in cache:
                    extra = load_extra(list(key))
                    if limit:
                        extra = extra.groupby("file", group_keys=False).head(limit).reset_index(drop=True)
                    cache[(key, fold)] = guard_extra(extra, a_train, {"val_fold": val}, near_dup=True)
                guarded, guard_rep = cache[(key, fold)]
            data = build_training_data(cfg, a_train, {"val_fold": val}, guarded=guarded)
            rep = data["report"]
            if key:
                rep.update(guard_rep)
            train, stage1 = data["train"], data["stage1"]
            out.setdefault(cfg["exp_id"], {})[str(fold)] = {
                "train_rows": int(len(train)),
                "train_label": {lab: int((train["label"] == lab).sum()) for lab in LABELS},
                "train_mix": mix(train), "source_a_rows": int((train["source"] == "youtube").sum()),
                "extra_rows": int(rep["extra_rows_used"]),
                "class_weights_from": cfg.get("class_weights_from", "all"),
                "class_weights": dict(zip(LABELS, [round(float(w), 3) for w in
                                                   class_weights(class_weight_labels(train, cfg))])), "stage1_rows": int(len(stage1)),
                "stage1_mix": mix(stage1) if len(stage1) else None, "val_fold_rows": int(len(val)),
                "report": rep,
            }
            print(f"{cfg['exp_id']} fold {fold}: train={len(train)} mix={mix(train)} extra={rep['extra_rows_used']}"
                  + (f" stage1={len(stage1)} mix={mix(stage1)}" if len(stage1) else ""), flush=True)
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", nargs="*", type=Path,
                   default=sorted((ROOT / "configs").glob("cv_mmbert_r*.yaml")))
    p.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--cv-folds", default="data/splits/cv_folds.csv")
    p.add_argument("--limit", type=int, default=None, help="dry run: N extra rows per file; writes to outputs/dryrun/")
    args = p.parse_args(argv)
    cfgs = [load_config(c) for c in args.configs]
    pool = load_cv_pool(args.cv_folds)
    stats = stats_for(cfgs, pool, args.folds, args.limit)
    out_dir = ROOT / ("outputs/dryrun/cv" if args.limit else "results/cv")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "recipe_stats.json"
    path.write_text(json.dumps({
        "experiment_id": "recipe_stats", "script": "scripts/recipe_stats.py",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": SEED,
        "config": {"configs": [Path(os.path.relpath(c, ROOT)).as_posix()
                               for c in args.configs], "folds": args.folds, "cv_folds": args.cv_folds,
                   "dry_run_limit": args.limit},
        "recipes": {cfg["exp_id"]: {k: cfg.get(k) for k in ("recipe", "extra_train", "extra_exclude",
                                                             "extra_only_labels", "extra_caps", "extra_priority",
                                                             "extra_weight", "class_weights_from",
                                                             "two_stage_epochs") if k in cfg} for cfg in cfgs},
        "stats": stats,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
