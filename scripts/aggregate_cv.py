"""Pool the out-of-fold (OOF) predictions of CV runs, compare them and write the CV report.

For each exp_id: pooled OOF Macro F1, Against F1 and accuracy with video-bootstrap 95% CIs (videos resampled, 1,000
draws), per-fold mean and sd, per-language and per-script scores, best epoch per fold and the median best epoch,
the validation-minus-train loss gap at the best epoch, the balanced-prior Macro F1 (OOF rows resampled to a 33/33/33
class mix, 1,000 draws, seed 42) and the selection score (mean of pooled and balanced-prior Macro F1).

Selection (``--select``): candidates are visited from cheapest to most expensive (``cost`` in each config); a
candidate replaces the current choice only if it beats it: selection score higher by >= 0.01 AND (video-bootstrap
95% CI of the paired difference excludes 0 OR the gain holds in >= 4 of 5 folds). See terralens.cv.

Outputs
    results/cv/<exp_id>_summary.json     one per exp_id
    results/cv/selection_<group>.json    with --select
    reports/cv_results.md                table over every summary + every selection file (generated, do not edit)
    With --limit: outputs/dryrun/cv/ and outputs/dryrun/cv_results.md (reads the dry-run OOF files).

Usage:
    python scripts/aggregate_cv.py --exp-id cv_mmbert_r0 cv_mmbert_r1 cv_mmbert_r2 cv_mmbert_r3 \\
        cv_mmbert_r4 cv_mmbert_r5 --select --group stage_a
    python scripts/aggregate_cv.py --all                      # every exp_id with fold files
    python scripts/aggregate_cv.py --all --limit 50           # dry run on outputs/dryrun/ (50 rows per fold)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from terralens.cv_summary import (dirs, load_fold_jsons, load_oof, rel, render_report,  # noqa: E402
                                  run_selection, summarise, write_json)

SEED = 42


def all_exp_ids(cv_dir: Path) -> list[str]:
    ids = set()
    for f in cv_dir.glob("*_fold*.json"):
        stem, _, k = f.stem.rpartition("_fold")
        if k.isdigit():
            ids.add(stem)
    return sorted(ids)


def aggregate(exp_ids: list[str], dry_run: bool = False, limit: int | None = None, n_boot: int = 1000,
              select: bool = False, group: str = "all", report: Path | None = None) -> dict:
    cv_dir, pred_dir = dirs(dry_run)
    summaries, oofs = {}, {}
    for e in exp_ids:
        oof = load_oof(e, pred_dir, limit)
        s = summarise(e, oof, load_fold_jsons(e, cv_dir), n_boot, SEED)
        path = write_json(cv_dir / f"{e}_summary.json", s)
        summaries[e], oofs[e] = s, oof
        print(f"{e}: folds={s['folds_present']} n={s['n']} macroF1={s['pooled']['macro_f1']} "
              f"{s['pooled']['ci95_video']['macro_f1']} againstF1={s['pooled']['against_f1']} "
              f"balanced={s['balanced_prior']['mean']} selection={s['selection_score']} "
              f"median best epoch={s['median_best_epoch']} -> {rel(path)}", flush=True)
    if select and len(summaries) > 1:
        sel = run_selection(summaries, oofs, group, n_boot, SEED)
        path = write_json(cv_dir / f"selection_{group}.json", sel)
        print(f"selection {group}: chosen {sel['chosen']}")
        for st in sel["steps"]:
            print(f"  {st['candidate']} vs {st['vs']}: beats={st['beats']} ({st['reason']})")
        print(f"-> {rel(path)}")
    all_summaries = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(cv_dir.glob("*_summary.json"))]
    selections = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(cv_dir.glob("selection_*.json"))]
    default = ROOT / "outputs" / "dryrun" / "cv_results.md" if dry_run else ROOT / "reports" / "cv_results.md"
    report = report or default
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render_report(all_summaries, selections), encoding="utf-8")
    print(f"wrote {rel(report)}")
    return summaries


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp-id", nargs="*", default=[])
    p.add_argument("--all", action="store_true", help="every exp_id that has fold files")
    p.add_argument("--select", action="store_true", help="apply the selection rule to the given exp_ids")
    p.add_argument("--group", default="all", help="name of the selection (results/cv/selection_<group>.json)")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--limit", type=int, default=None,
                   help="dry run: read outputs/dryrun/, use at most N rows per fold, write to outputs/dryrun/")
    args = p.parse_args(argv)
    dry = bool(args.limit)
    cv_dir, _ = dirs(dry)
    ids = all_exp_ids(cv_dir) if args.all else args.exp_id
    if not ids:
        p.error("give --exp-id ... or --all")
    aggregate(ids, dry, args.limit, 200 if dry else args.n_boot, args.select, args.group)


if __name__ == "__main__":
    main()
