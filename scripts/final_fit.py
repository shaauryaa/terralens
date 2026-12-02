"""Final fit of the configuration chosen by cross-validation, with a fixed number of epochs (no early stopping, no
logit offsets).

Modes
    --mode test-check   train on train + val (+ the recipe's extra data), score the untouched test split ONCE and
                        write results/final_test_check.json (Macro F1, Against F1, accuracy, per-class P/R/F1,
                        confusion matrix, per-language and per-script scores, comment- and video-bootstrap CIs).
                        Also scores the challenge set and the noisy test copy when their files exist, and the
                        balanced-prior Macro F1 (33/33/33 resampling). This is the only test scoring of the final system; the script refuses to overwrite the file
                        unless --force is given.
    --mode all --safety-net
                        Stage 0: an early model of a fixed configuration (mmBERT R0, 3 epochs = best epoch of the
                        earlier e2_mmbert run), saved as <exp_id>_safetynet; its card says it is not the final model.
    --mode all          train on ALL labelled Source A comments (train + val + test = 3,825) (+ extra data) with
                        the same fixed epochs, and save the model with model_card.json (--save-model-dir). The card
                        states that the model saw all labelled data and that its metrics come from CV and the test
                        check. Writes results/final_fit_<exp_id>.json (training record, no metrics).

Epochs: ``--epochs`` (may be fractional, e.g. 1.5 for QLoRA evaluated every half epoch); by default the median best
epoch from results/cv/<exp_id>_summary.json. The learning-rate schedule spans the config's maximum epochs, as in CV,
and training stops after ``--epochs``, so the final fit follows the same trajectory as the CV runs.

Usage:
    python scripts/final_fit.py --config configs/cv_mmbert_r1.yaml --mode test-check
    python scripts/final_fit.py --config configs/cv_mmbert_r1.yaml --mode all --save-model-dir outputs/models
    python scripts/final_fit.py --config configs/cv_qlora.yaml --recipe-from configs/cv_mmbert_r1.yaml --epochs 1.5 \\
        --mode all --save-model-dir outputs/models
    python scripts/final_fit.py --config configs/cv_mmbert_r0.yaml --mode all --epochs 1 --limit 32 \\
        --model hf-internal-testing/tiny-random-bert --save-model-dir outputs/dryrun/models   # CPU dry run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from terralens.models.encoder import apply_cli_recipe, load_config, resolve_exp_id, train_final  # noqa: E402


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--mode", choices=["test-check", "all"], required=True)
    p.add_argument("--epochs", type=float, default=None, help="default: median best epoch of the CV summary")
    p.add_argument("--cv-summary", default=None, help="default: results/cv/<exp_id>_summary.json")
    p.add_argument("--recipe-from", default=None, help="take the data-recipe keys from this config")
    p.add_argument("--model", default=None, help="override model_name (tiny model for a dry run)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--save-model-dir", default=None, help="save the trained model here (folder <dir>/<exp_id>)")
    p.add_argument("--results-dir", default=None)
    p.add_argument("--force", action="store_true", help="test-check: overwrite results/final_test_check.json")
    p.add_argument("--extra-max-rows", type=int, default=None,
                   help="cap the extra rows (stratified), as in the CV run of this configuration")
    p.add_argument("--safety-net", action="store_true",
                   help="mode all only: an early model trained before CV chose anything (exp_id gets _safetynet; "
                        "the model card says it is not the selected final model)")
    p.add_argument("--limit", type=int, default=None, help="dry run: N rows per frame; writes to outputs/dryrun/")
    args = p.parse_args(argv)
    if args.safety_net and args.mode != "all":
        p.error("--safety-net needs --mode all")
    cfg = apply_cli_recipe(load_config(args.config, {"model_name": args.model, "seed": args.seed}), args.recipe_from)
    if args.extra_max_rows is not None:
        cfg["extra_max_rows"] = args.extra_max_rows
    if args.mode == "all" and int(cfg["seed"]) != 42:
        cfg["exp_suffix"] = f"_s{cfg['seed']}"  # one model folder per seed, named as in CV (cv_mmbert_r5_s43)
    if args.safety_net:
        cfg["exp_suffix"] = cfg.get("exp_suffix", "") + "_safetynet"
    if args.limit:
        cfg["n_boot"] = 50
    exp_id = resolve_exp_id(cfg)
    summary = Path(args.cv_summary) if args.cv_summary else ROOT / "results" / "cv" / f"{exp_id}_summary.json"
    epochs = args.epochs
    if epochs is None and args.safety_net:
        p.error("--safety-net needs --epochs (no CV summary exists yet)")
    if epochs is None:
        if not summary.exists():
            p.error(f"--epochs not given and {summary} not found (run CV and scripts/aggregate_cv.py first)")
        epochs = json.loads(summary.read_text(encoding="utf-8")).get("median_best_epoch")
        if epochs is None:
            p.error(f"{summary} has no median_best_epoch")
        print(f"epochs = median best epoch from {summary.name}: {epochs:g}")
    if epochs <= 0:
        p.error("--epochs must be > 0")
    train_final(cfg, args.mode, float(epochs), limit=args.limit, results_dir=args.results_dir,
                save_model_dir=args.save_model_dir, force=args.force,
                cv_summary=str(summary) if summary.exists() and not args.safety_net else None,
                role="safety_net" if args.safety_net else "final")


if __name__ == "__main__":
    main()
