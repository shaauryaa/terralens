"""Combine the out-of-fold (OOF) probabilities of 2 or 3 CV runs and score the ensemble like any other CV run.

Two variants are written:
    <name>_mean     equal-weight mean of the members' probabilities
    <name>_nested   weighted mean; the weights used for fold K are chosen on the OTHER folds only (grid on the
                    simplex, step 0.1, maximising mean(Macro F1, class-reweighted Macro F1) of those folds), so the
                    OOF score is not tuned on the rows it scores. The weights chosen on all folds together are
                    reported as ``deploy_weights`` (what an ensemble.json for prediction would use).
Prompted-LLM members only give a label: their OOF "probabilities" are one-hot (terralens.models.llm_prompt).
Members are aligned on comment id; only comments every member has a prediction for are used.

Each variant gets OOF files, fold JSONs and a summary (the same metrics and selection score as
scripts/aggregate_cv.py), and the report reports/cv_results.md is regenerated. The cost of an ensemble is the sum
of its members' costs.

Usage:
    python scripts/ensemble_cv.py --members cv_mmbert_r1 cv_qlora_r1 --name ens_mmbert_qlora
    python scripts/ensemble_cv.py --members cv_mmbert_r1 cv_qlora_r1 cv_qwen3_8b_5shot --name ens3
    python scripts/ensemble_cv.py --members cv_mmbert_r0 cv_qwen3_8b_5shot --name ens_dry --limit 50   # dry run
"""

from __future__ import annotations

import argparse
import sys
from functools import reduce
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from terralens.cv import average_probs, nested_cv_weights, proba_to_labels, weight_grid, write_oof  # noqa: E402
from terralens.cv import confusion, macro_from_cm, reweighted_macro_f1  # noqa: E402
from terralens.cv_summary import dirs, load_fold_jsons, load_oof, rel, write_json  # noqa: E402
from terralens.reporting import now  # noqa: E402

SEED = 42
STEP = 0.1


def aligned(members: list[str], pred_dir: Path, limit: int | None = None):
    oofs = [load_oof(m, pred_dir, limit) for m in members]
    common = reduce(lambda a, b: a & b, [set(o["id"]) for o in oofs])
    base = oofs[0][oofs[0]["id"].isin(common)].reset_index(drop=True)
    probs = [o.set_index("id").loc[base["id"], [f"prob_{lab}" for lab in ("Favour", "Against", "None")]]
             .to_numpy(dtype=float) for o in oofs]
    dropped = {m: int(len(o) - len(common)) for m, o in zip(members, oofs)}
    return base, probs, dropped


def deploy_weights(gold, probs) -> list[float]:
    best, best_w = -1.0, None
    for w in weight_grid(len(probs), STEP):
        pred = proba_to_labels(average_probs(probs, w))
        s = (macro_from_cm(confusion(gold, pred)) + reweighted_macro_f1(gold, pred)) / 2
        if s > best + 1e-12:
            best, best_w = s, w
    return list(best_w)


def write_variant(name: str, base, proba: np.ndarray, members: list[str], member_jsons: list[list[dict]],
                  weights_by_fold: dict, cv_dir: Path, pred_dir: Path, limit, extra: dict) -> None:
    pred = proba_to_labels(proba)
    cost = sum((js[0].get("cost") or 0) if js else 0 for js in member_jsons)
    n_folds = max((js[0].get("n_folds") or 0) if js else 0 for js in member_jsons) or int(base["fold"].max()) + 1
    for k in sorted(base["fold"].unique()):
        m = (base["fold"] == k).to_numpy()
        part = base[m].rename(columns={"gold": "label"})
        oof_path = write_oof(pred_dir / f"{name}_fold{k}.csv", part, int(k), [pred[i] for i in np.flatnonzero(m)],
                             proba[m])
        payload = {"experiment_id": f"{name}_fold{k}", "timestamp": now(), "kind": "cv_fold",
                   "model_kind": "ensemble", "exp_id_base": name, "fold": int(k), "n_folds": n_folds,
                   "members": members, "weights": weights_by_fold.get(str(k)), "cost": cost, "seed": SEED,
                   "dry_run_limit": limit, "history": [], "best_epoch": None, "best": {},
                   "config": {"members": members, **extra}, "recipe": {},
                   "oof_file": rel(oof_path)}
        write_json(cv_dir / f"{name}_fold{k}.json", payload)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--members", nargs="+", required=True)
    p.add_argument("--name", required=True, help="ensemble id (variants <name>_mean and <name>_nested)")
    p.add_argument("--limit", type=int, default=None,
                   help="dry run: read outputs/dryrun/, at most N rows per fold, write to outputs/dryrun/")
    args = p.parse_args(argv)
    if not 2 <= len(args.members) <= 3:
        p.error("give 2 or 3 members")
    dry = bool(args.limit)
    cv_dir, pred_dir = dirs(dry)
    base, probs, dropped = aligned(args.members, pred_dir, args.limit)
    print(f"{len(base)} comments in common; rows without a prediction from every member: {dropped}")
    member_jsons = [load_fold_jsons(m, cv_dir) for m in args.members]
    gold, folds = base["gold"].to_numpy(dtype=object), base["fold"].to_numpy()

    mean = average_probs(probs)
    write_variant(f"{args.name}_mean", base, mean, args.members, member_jsons,
                  {str(k): [round(1 / len(probs), 4)] * len(probs) for k in sorted(set(folds))}, cv_dir, pred_dir,
                  args.limit, {"combination": "equal-weight mean of probabilities"})
    nested, by_fold = nested_cv_weights(gold, probs, folds, STEP)
    dw = deploy_weights(gold, probs)
    write_variant(f"{args.name}_nested", base, nested, args.members, member_jsons, by_fold, cv_dir, pred_dir,
                  args.limit, {"combination": f"weighted mean; weights for fold K chosen on the other folds "
                                              f"(grid step {STEP}); deploy weights chosen on all folds",
                               "weights_by_fold": by_fold, "deploy_weights": dw})
    print(f"nested weights by fold: {by_fold}; deploy weights (all folds): {dw}")
    from aggregate_cv import aggregate

    aggregate([f"{args.name}_mean", f"{args.name}_nested"], dry, None, 200 if dry else 1000)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "scripts"))
    main()
