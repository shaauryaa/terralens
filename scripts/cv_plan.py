"""CV launch plan: the Kaggle push commands for Stage A, B and C, in launch order, with estimated GPU minutes.

All estimates are *estimated* (nothing is run); they are computed from measured speeds and row counts:
    encoder s/row/epoch     results/e2_mmbert.json, e2_indicbertv2.json, e2_xlmr.json
                            (seconds_per_epoch_mean / train rows)
    QLoRA s/row/epoch       results/e4_qlora.json (87 min per epoch on 14,279 rows), scaled by the mean prompt
                            length at max_length 192 vs 160 (results/token_lengths.json)
    QLoRA / LLM inference   results/diagnostics.json (gpu_inference_from_results, seconds per 1,000 comments)
    rows per fold           results/cv/recipe_stats.json (training rows, stage-1 rows, validation-fold rows)
Assumptions: encoders run 4 of at most 5 epochs (best epoch 3 + 1 of patience; E2 / E3 runs peaked at epochs 2-4),
worst case 5; QLoRA runs its maximum of 2 epochs with 4 evaluations; 1.5 min (encoder) / 4 min (QLoRA, LLM) per
command for start-up, model loading and the near-duplicate check; 5 min per kernel for pip and setup. XLM-R large
has no measured speed: 3x XLM-R base is assumed.

Output: results/cv/launch_plan.json (printed as well).

Usage:
    python scripts/cv_plan.py                    # best Stage-A recipe read from results/cv/selection_stage_a.json
    python scripts/cv_plan.py --recipe r1
    python scripts/kaggle_jobs.py plan           # same
    python scripts/cv_plan.py --limit 1          # dry run: print only, write nothing
"""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RECIPES = ["r0", "r1", "r2", "r3", "r4", "r5"]
FOLDS = [0, 1, 2, 3, 4]
ENC_EPOCHS_EXPECTED, ENC_EPOCHS_MAX = 4, 5
QLORA_EPOCHS, QLORA_EVALS = 2, 4
OVERHEAD_ENC, OVERHEAD_BIG, OVERHEAD_KERNEL = 1.5, 4.0, 5.0
XLMR_LARGE_FACTOR = 3.0
TEN_HOURS = 600
KERNEL_BUDGET = 690  # scripts/kaggle_jobs.py --budget-minutes default (Kaggle stops a session at 12 h)
QPIP = ["transformers>=4.56", "peft>=0.13", "bitsandbytes>=0.45", "accelerate>=1.0", "emoji", "regex", "pyyaml", "ftfy"]


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def speeds() -> dict:
    def per_row(name):
        r = _load(RES / f"{name}.json")
        return r["seconds_per_epoch_mean"] / r["data"]["train"] if r else None

    tl = _load(RES / "token_lengths.json").get("by_max_length", {})
    ratio = (tl["192"]["mean_input_tokens"] / tl["160"]["mean_input_tokens"]) if tl else 1.0
    gi = _load(RES / "diagnostics.json").get("gpu_inference_from_results", {})
    sp = {
        "mmbert": per_row("e2_mmbert"), "indicbertv2": per_row("e2_indicbertv2"),
        "xlmr_large": (per_row("e2_xlmr") or 0) * XLMR_LARGE_FACTOR,
        "qlora_train": (per_row("e4_qlora") or 0) * ratio,
        "qlora_eval": gi.get("e4_qlora", {}).get("seconds_per_1000", 0) / 1000 * ratio,
        "qwen8b_0shot": gi.get("e1_qwen3_8b_0shot", {}).get("seconds_per_1000", 0) / 1000,
        "qwen8b_5shot": gi.get("e1_qwen3_8b_5shot", {}).get("seconds_per_1000", 0) / 1000,
        "gemma12b_0shot": gi.get("e1_gemma3_12b_0shot", {}).get("seconds_per_1000", 0) / 1000,
        "qlora_len_ratio_192_vs_160": round(ratio, 4),
    }
    return sp


def rows(recipe: str) -> dict:
    st = _load(RES / "cv" / "recipe_stats.json").get("stats", {}).get(f"cv_mmbert_{recipe}", {})
    if not st:
        raise SystemExit("results/cv/recipe_stats.json missing: run python scripts/recipe_stats.py first")
    return {str(k): {"train": v["train_rows"], "stage1": v["stage1_rows"], "val": v["val_fold_rows"]}
            for k, v in st.items()}


def enc_minutes(s_row: float, r: dict, epochs: int) -> float:
    return OVERHEAD_ENC + (epochs * r["train"] + r["stage1"]) * s_row / 60


def qlora_minutes(sp: dict, r: dict) -> float:
    return OVERHEAD_BIG + ((QLORA_EPOCHS * r["train"] + r["stage1"]) * sp["qlora_train"]
                           + QLORA_EVALS * r["val"] * sp["qlora_eval"]) / 60


def best_recipe(arg: str | None) -> tuple[str, str]:
    if arg:
        return arg, "given with --recipe"
    sel = _load(RES / "cv" / "selection_stage_a.json")
    if sel.get("chosen"):
        return sel["chosen"].rsplit("_", 1)[-1], "results/cv/selection_stage_a.json"
    return "<K>", "not known yet: run Stage A and aggregate first (placeholder <K>)"


def job(name: str, cmds: list[str], folds: list[int] | None, pip: list[str] | None, minutes: float,
        worst: float | None, note: str) -> dict:
    """One push command on one line (works in bash and PowerShell); pip specs are quoted (``>=`` is a redirect)."""
    parts = ["python scripts/kaggle_jobs.py push", f"--name {name}"]
    if folds:
        parts.append("--folds " + " ".join(map(str, folds)))
    if pip:
        parts.append("--pip " + " ".join(f'"{x}"' for x in pip))
    parts += [f'--cmd "{c}"' for c in cmds]
    return {"name": name, "push": " ".join(parts), "folds": folds, "estimated_gpu_minutes": round(minutes),
            "estimated_gpu_minutes_worst": round(worst) if worst else None, "note": note}


def split_folds(per_fold: dict[int, float], budget: float = KERNEL_BUDGET - OVERHEAD_KERNEL) -> list[list[int]]:
    """Consecutive fold groups whose summed minutes fit one kernel's budget (with a 10% margin)."""
    groups, cur, tot = [], [], 0.0
    for k in sorted(per_fold):
        m = per_fold[k] * 1.1
        if cur and tot + m > budget:
            groups.append(cur)
            cur, tot = [], 0.0
        cur.append(k)
        tot += m
    if cur:
        groups.append(cur)
    return groups


def qlora_jobs(sp: dict, recipe: str, rr: dict, note: str, folds=FOLDS) -> list[dict]:
    per_fold = {k: qlora_minutes(sp, rr[str(k)]) for k in folds}
    groups = split_folds(per_fold)
    extra = "" if recipe == "r0" else f"--recipe-from configs/cv_mmbert_{recipe}.yaml "
    cmd = f"python -m terralens.models.encoder --config configs/cv_qlora.yaml {extra}--fold {{fold}}"
    out = []
    for i, g in enumerate(groups):
        name = f"cv-b-{recipe}" + (f"-{i + 1}" if len(groups) > 1 else "")
        out.append({**job(name, [cmd], g, QPIP, OVERHEAD_KERNEL + sum(per_fold[k] for k in g), None,
                          note + (f" (kernel {i + 1} of {len(groups)}: one kernel cannot hold all folds)"
                                  if len(groups) > 1 else "")), "stage": "B"})
    return out


def plan(recipe_arg: str | None = None) -> dict:
    sp = speeds()
    best, best_src = best_recipe(recipe_arg)
    known = best != "<K>"
    qpip = QPIP
    jobs = []
    # Stage A
    per_recipe = {}
    for rc in RECIPES:
        rr = rows(rc)
        per_recipe[rc] = (sum(enc_minutes(sp["mmbert"], rr[str(k)], ENC_EPOCHS_EXPECTED) for k in FOLDS),
                          sum(enc_minutes(sp["mmbert"], rr[str(k)], ENC_EPOCHS_MAX) for k in FOLDS))
    a_exp = OVERHEAD_KERNEL + sum(v[0] for v in per_recipe.values())
    a_max = OVERHEAD_KERNEL + sum(v[1] for v in per_recipe.values())
    a_cmds = [f"python -m terralens.models.encoder --config configs/cv_mmbert_{rc}.yaml --fold {{fold}}"
              for rc in RECIPES]
    jobs.append({**job("cv-a", a_cmds, FOLDS, None, a_exp, a_max,
                       "Stage A: mmBERT-base, recipes R0-R5, 5 folds each (30 runs), seed 42"),
                 "per_recipe_minutes": {rc: [round(v[0]), round(v[1])] for rc, v in per_recipe.items()}, "stage": "A"})
    # Stage C (independent of the recipe; can run alongside Stage A)
    pool = sum(r["val"] for r in rows("r0").values())
    c_min = OVERHEAD_KERNEL + 2 * OVERHEAD_BIG + pool * (sp["qwen8b_0shot"] + sp["qwen8b_5shot"]) / 60
    jobs.append({**job("cv-c", ["python -m terralens.models.llm_prompt --config configs/cv_qwen3_8b_0shot.yaml "
                                "--cv-folds data/splits/cv_folds.csv",
                                "python -m terralens.models.llm_prompt --config configs/cv_qwen3_8b_5shot.yaml "
                                "--cv-folds data/splits/cv_folds.csv"], None, qpip, c_min, None,
                       f"Stage C: prompted Qwen3-8B 0-shot and 5-shot over the whole pool ({pool} comments)"),
                 "stage": "C"})
    # Stage B
    rb = rows(best) if known else rows("r0")
    by_recipe = {rc: round(OVERHEAD_KERNEL + sum(qlora_minutes(sp, r) for r in rows(rc).values())) for rc in RECIPES}
    jobs += qlora_jobs(sp, "r0", rows("r0"), "Stage B: QLoRA Qwen3-4B, R0, max_length 192")
    if best != "r0":
        jobs += qlora_jobs(sp, best, rb, f"Stage B: QLoRA Qwen3-4B, best Stage-A recipe {best}"
                           + ("" if known else " (estimated with R0 rows until the recipe is known; see "
                                               "stage_b_minutes_per_recipe)"))
    b_total = sum(j["estimated_gpu_minutes"] for j in jobs if j["stage"] == "B")
    three_fold = None
    worst_b = by_recipe["r0"] + max(v for k, v in by_recipe.items() if k != "r0")
    if b_total > TEN_HOURS or (not known and worst_b > TEN_HOURS):
        f3 = [0, 1, 2]
        three = {rc: round(OVERHEAD_KERNEL + sum(qlora_minutes(sp, rows(rc)[str(k)]) for k in f3)) for rc in RECIPES}
        three_fold = {"folds": f3, "estimated_gpu_minutes_by_recipe": three,
                      "how": "push the Stage B jobs with --folds 0 1 2 instead of 0 1 2 3 4; aggregate_cv compares "
                             "runs on their common comments (3 of 5 folds) and then asks for 3 of 3 fold wins"}
    # optional
    rbest = rb
    opt = [
        job("cv-a-opt", [f"python -m terralens.models.encoder --config configs/cv_indicbertv2.yaml --recipe-from "
                         f"configs/cv_mmbert_{best}.yaml --fold {{fold}}",
                         f"python -m terralens.models.encoder --config configs/cv_xlmr_large.yaml --recipe-from "
                         f"configs/cv_mmbert_{best}.yaml --fold {{fold}}"], FOLDS, None,
            OVERHEAD_KERNEL + sum(enc_minutes(sp["indicbertv2"], r, ENC_EPOCHS_EXPECTED)
                                  + enc_minutes(sp["xlmr_large"], r, ENC_EPOCHS_EXPECTED) for r in rbest.values()),
            None, "optional Stage A: IndicBERT v2 and XLM-R large with the best recipe (XLM-R large speed assumed)"),
        job("cv-c-gemma", ["python -m terralens.models.llm_prompt --config configs/cv_gemma3_12b_0shot.yaml "
                           "--cv-folds data/splits/cv_folds.csv"], None, qpip,
            OVERHEAD_KERNEL + OVERHEAD_BIG + pool * sp["gemma12b_0shot"] / 60, None,
            "optional Stage C: Gemma 3 12B 0-shot (slow)"),
    ]
    main_total = sum(j["estimated_gpu_minutes"] for j in jobs)
    return {"experiment_id": "launch_plan", "script": "scripts/cv_plan.py", "seed": None,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "note": "all minutes are estimated, not measured", "best_recipe": best, "best_recipe_source": best_src,
            "speeds_seconds_per_row": {k: round(v, 5) if isinstance(v, float) else v for k, v in sp.items()},
            "assumptions": {"encoder_epochs_expected": ENC_EPOCHS_EXPECTED, "encoder_epochs_max": ENC_EPOCHS_MAX,
                            "qlora_epochs": QLORA_EPOCHS, "qlora_evaluations": QLORA_EVALS,
                            "overhead_minutes": {"encoder_command": OVERHEAD_ENC, "qlora_or_llm_command": OVERHEAD_BIG,
                                                 "kernel": OVERHEAD_KERNEL},
                            "xlmr_large_vs_base_speed": XLMR_LARGE_FACTOR},
            "order": ["dataset", *[j["name"] for j in jobs]],
            "jobs": jobs, "stage_b_minutes_per_recipe": by_recipe,
            "stage_b_three_fold_variant": three_fold, "optional_jobs": opt,
            "total_estimated_gpu_minutes": round(main_total),
            "qlora_mean_fold_rows": {"r0": round(statistics.mean(r["train"] for r in rows("r0").values())),
                                     best: round(statistics.mean(r["train"] for r in rb.values()))}}


def print_plan(recipe: str | None = None, write: bool = True) -> dict:
    pl = plan(recipe)
    print("Launch order (all GPU minutes are estimated):\n")
    print("0. python scripts/kaggle_jobs.py dataset --message \"cv folds\"   (refresh the private data set; no GPU)\n")
    for i, j in enumerate(pl["jobs"], 1):
        worst = f", worst case {j['estimated_gpu_minutes_worst']}" if j.get("estimated_gpu_minutes_worst") else ""
        print(f"{i}. [{j['stage']}] {j['name']}: ~{j['estimated_gpu_minutes']} GPU min{worst}. {j['note']}")
        print(f"   {j['push']}\n")
    print(f"Total of the jobs above: ~{pl['total_estimated_gpu_minutes']} GPU min "
          f"(~{pl['total_estimated_gpu_minutes'] / 60:.1f} h). "
          f"Best recipe: {pl['best_recipe']} ({pl['best_recipe_source']}).")
    print("Stage B (QLoRA, 5 folds) GPU min per recipe: "
          + ", ".join(f"{k} {v}" for k, v in pl["stage_b_minutes_per_recipe"].items()))
    if pl["stage_b_three_fold_variant"]:
        v = pl["stage_b_three_fold_variant"]
        print("Stage B may exceed 10 GPU hours: 3-fold variant (folds 0-2), GPU min per recipe: "
              + ", ".join(f"{k} {m}" for k, m in v["estimated_gpu_minutes_by_recipe"].items()) + f"; {v['how']}.")
    print("\nOptional:")
    for j in pl["optional_jobs"]:
        print(f"- {j['name']}: ~{j['estimated_gpu_minutes']} GPU min. {j['note']}\n   {j['push']}")
    if write:
        path = RES / "cv" / "launch_plan.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(pl, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {path.relative_to(ROOT).as_posix()}")
    return pl


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recipe", default=None, help="best Stage-A recipe (default: results/cv/selection_stage_a.json)")
    p.add_argument("--limit", type=int, default=None, help="dry run: print only, write nothing")
    args = p.parse_args(argv)
    print_plan(args.recipe, write=not args.limit)


if __name__ == "__main__":
    main()
