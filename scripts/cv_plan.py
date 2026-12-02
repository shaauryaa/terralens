"""GPU launch plan: every Kaggle job from the safety-net model to the final fit, in launch order, with estimated GPU
minutes. Each job is pushed with ``python scripts/kaggle_jobs.py push-plan --job <name>``, which rebuilds this plan
and pushes exactly the job printed here (no placeholders: jobs that depend on a CV result read it from
results/cv/selection_stage_a.json or results/cv/selection_final.json and refuse to run before it exists).

Jobs
    stage0-safety  mmBERT R0 trained on all 3,825 labelled comments for the best epoch of the earlier e2_mmbert run,
                   saved as a safety-net model (its card says it is not the selected final model)
    cv-a           Stage A: mmBERT R0-R5, 5 folds each
    cv-c           Stage C: prompted Qwen3-8B 0-shot and 5-shot over the CV pool
    cv-b-r0        Stage B: QLoRA Qwen3-4B, R0
    cv-b-best      Stage B: QLoRA with the best Stage-A recipe (after aggregating Stage A)
    final          test check, then the final fit of the selected system (after aggregating everything)
    cv-distill     mmBERT R5 distilled from the prompted Qwen3-8B 5-shot OOF probabilities, 5 folds (needs
                   data/teacher/cv_qwen3_8b_5shot_oof.csv from scripts/make_teacher_probs.py, bundled with the code)

GPU budget rule for Stage B: a QLoRA recipe may use at most ``STAGE_B_LIMIT`` (240) GPU minutes. If 5 folds are
estimated above that, the plan uses folds 0-2; if 3 folds are still above it, the recipe's extra rows are capped
(``--extra-max-rows``: stratified by label x source_dataset, seed 42) to the largest cap that fits. The cap is
recorded in the run's JSON (config and recipe) and in the model card, and the final fit of that system uses it too.

All minutes are *estimated*, computed from measured speeds and row counts:
    encoder s/row/epoch     results/e2_mmbert.json (seconds_per_epoch_mean / train rows), also IndicBERT v2, XLM-R
    QLoRA s/row/epoch       results/e4_qlora.json (87 min per epoch on 14,279 rows), scaled by the mean prompt
                            length at max_length 192 vs 160 (results/token_lengths.json)
    QLoRA / LLM inference   results/diagnostics.json (gpu_inference_from_results, seconds per 1,000 comments)
    rows per fold           results/cv/recipe_stats.json; labelled comments: results/diagnostics.json
Assumptions: encoders run 4 of at most 5 epochs in CV (worst case 5); QLoRA runs its maximum of 2 epochs with 4
evaluations; 1.5 min (encoder) / 4 min (QLoRA, LLM) per command for start-up, model loading and the near-duplicate
check; 5 min per kernel for pip and setup. XLM-R large has no measured speed: 3x XLM-R base is assumed.

Output: results/cv/launch_plan.json (printed as well).

Usage:
    python scripts/cv_plan.py                    # also: python scripts/kaggle_jobs.py plan
    python scripts/cv_plan.py --recipe r1        # pretend Stage A chose r1 (planning only)
    python scripts/cv_plan.py --limit 1          # dry run: print only, write nothing
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RECIPES = ["r0", "r1", "r2", "r3", "r4", "r5"]
FOLDS = [0, 1, 2, 3, 4]
FOLDS_3 = [0, 1, 2]
ENC_EPOCHS_EXPECTED, ENC_EPOCHS_MAX = 4, 5
QLORA_EPOCHS, QLORA_EVALS = 2, 4
OVERHEAD_ENC, OVERHEAD_BIG, OVERHEAD_KERNEL = 1.5, 4.0, 5.0
XLMR_LARGE_FACTOR = 3.0
STAGE_B_LIMIT = 240
TOTAL_TARGET = 600
CAP_STEP = 50
KERNEL_BUDGET = 690  # scripts/kaggle_jobs.py --budget-minutes default (Kaggle stops a session at 12 h)
QPIP = ["transformers>=4.56", "peft>=0.13", "bitsandbytes>=0.45", "accelerate>=1.0", "emoji", "regex", "pyyaml", "ftfy"]
STAGE_A_IDS = [f"cv_mmbert_{r}" for r in RECIPES]
FINAL_SEEDS = [42, 43, 44]
DISTILL_TEACHER = ROOT / "data" / "teacher" / "cv_qwen3_8b_5shot_oof.csv"  # scripts/make_teacher_probs.py


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def speeds() -> dict:
    def per_row(name):
        r = _load(RES / f"{name}.json")
        return r["seconds_per_epoch_mean"] / r["data"]["train"] if r else None

    tl = _load(RES / "token_lengths.json").get("by_max_length", {})
    ratio = (tl["192"]["mean_input_tokens"] / tl["160"]["mean_input_tokens"]) if tl else 1.0
    gi = _load(RES / "diagnostics.json").get("gpu_inference_from_results", {})
    return {
        "mmbert": per_row("e2_mmbert"), "indicbertv2": per_row("e2_indicbertv2"),
        "xlmr_large": (per_row("e2_xlmr") or 0) * XLMR_LARGE_FACTOR,
        "qlora_train": (per_row("e4_qlora") or 0) * ratio,
        "qlora_eval": gi.get("e4_qlora", {}).get("seconds_per_1000", 0) / 1000 * ratio,
        "qwen8b_0shot": gi.get("e1_qwen3_8b_0shot", {}).get("seconds_per_1000", 0) / 1000,
        "qwen8b_5shot": gi.get("e1_qwen3_8b_5shot", {}).get("seconds_per_1000", 0) / 1000,
        "gemma12b_0shot": gi.get("e1_gemma3_12b_0shot", {}).get("seconds_per_1000", 0) / 1000,
        "qlora_len_ratio_192_vs_160": round(ratio, 4),
    }


def rows(recipe: str) -> dict:
    st = _load(RES / "cv" / "recipe_stats.json").get("stats", {}).get(f"cv_mmbert_{recipe}", {})
    if not st:
        raise SystemExit("results/cv/recipe_stats.json missing: run python scripts/recipe_stats.py first")
    return {str(k): {"train": v["train_rows"], "a": v["source_a_rows"], "extra": v["extra_rows"],
                     "stage1": v["stage1_rows"], "val": v["val_fold_rows"]} for k, v in st.items()}


def labelled_total() -> int:
    return int(_load(RES / "diagnostics.json")["class_balance"]["source_a"]["overall"]["total"])


def safety_epochs() -> float:
    return float(_load(RES / "e2_mmbert.json")["best_epoch"])


def enc_minutes(s_row: float, r: dict, epochs: float) -> float:
    return OVERHEAD_ENC + (epochs * r["train"] + r["stage1"]) * s_row / 60


def qlora_minutes(sp: dict, r: dict, cap: int | None = None, epochs: float = QLORA_EPOCHS,
                  evals: int = QLORA_EVALS) -> float:
    """One QLoRA run: training rows = Source A + extra (two-stage: extra once in stage 1), extra capped at ``cap``."""
    extra = r["extra"] if cap is None else min(r["extra"], cap)
    train, stage1 = (r["a"], extra) if r["stage1"] else (r["a"] + extra, 0)
    return OVERHEAD_BIG + ((epochs * train + stage1) * sp["qlora_train"] + evals * r["val"] * sp["qlora_eval"]) / 60


def stage_b(sp: dict, recipe: str) -> dict:
    """Folds and extra-row cap so that QLoRA CV of ``recipe`` fits STAGE_B_LIMIT minutes."""
    rr = rows(recipe)

    def total(folds, cap):
        return OVERHEAD_KERNEL + sum(qlora_minutes(sp, rr[str(k)], cap) for k in folds)

    folds, cap, steps = FOLDS, None, []
    t5 = total(FOLDS, None)
    if t5 > STAGE_B_LIMIT:
        folds = FOLDS_3
        steps.append(f"5 folds ~{t5:.0f} min > {STAGE_B_LIMIT}: use folds 0-2 (~{total(folds, None):.0f} min)")
    if total(folds, None) > STAGE_B_LIMIT:
        max_extra = max(r["extra"] for r in rr.values())
        cap = 0
        for c in range(max_extra - max_extra % CAP_STEP, -1, -CAP_STEP):
            if total(folds, c) <= STAGE_B_LIMIT:
                cap = c
                break
        steps.append(f"3 folds still ~{total(folds, None):.0f} min: cap extra rows at {cap} "
                     f"(of up to {max_extra}; stratified by label x source_dataset, seed 42) -> "
                     f"~{total(folds, cap):.0f} min")
    return {"recipe": recipe, "folds": folds, "extra_max_rows": cap, "minutes": total(folds, cap), "steps": steps}


def best_recipe(arg: str | None) -> tuple[str | None, str]:
    if arg:
        return arg, "given with --recipe (planning only)"
    sel = _load(RES / "cv" / "selection_stage_a.json")
    if sel.get("chosen"):
        return sel["chosen"].rsplit("_", 1)[-1], "results/cv/selection_stage_a.json"
    return None, "not known yet: aggregate Stage A first"


def push_cmd(name: str, cmds: list[str], folds, pip, include) -> str:
    parts = ["python scripts/kaggle_jobs.py push", f"--name {name}"]
    if folds:
        parts.append("--folds " + " ".join(map(str, folds)))
    if pip:
        parts.append("--pip " + " ".join(f'"{x}"' for x in pip))
    if include:
        parts.append("--include " + " ".join(include))
    parts += [f'--cmd "{c}"' for c in cmds]
    return " ".join(parts)


def job(name: str, stage: str, cmds: list[str], minutes: float, note: str, folds=None, pip=None, include=None,
        worst: float | None = None, available: bool = True, needs: str | None = None, **extra) -> dict:
    """One Kaggle job; ``push`` is the command to type, ``push_expanded`` what it runs."""
    return {"name": name, "stage": stage, "cmds": cmds, "folds": folds, "pip": pip, "include": include or [],
            "estimated_gpu_minutes": round(minutes), "estimated_gpu_minutes_worst": round(worst) if worst else None,
            "note": note, "available": available, "needs": needs,
            "push": f"python scripts/kaggle_jobs.py push-plan --job {name}",
            "push_expanded": push_cmd(name, cmds, folds, pip, include) if available else None,
            "fetch": f"python scripts/kaggle_jobs.py fetch --name {name}", **extra}


def qlora_cmd(recipe: str, cap: int | None) -> str:
    extra = "" if recipe == "r0" else f"--recipe-from configs/cv_mmbert_{recipe}.yaml "
    capf = f"--extra-max-rows {cap} " if cap is not None else ""
    return f"python -m terralens.models.encoder --config configs/cv_qlora.yaml {extra}{capf}--fold {{fold}}"


def final_spec(exp_id: str, summary: dict) -> dict:
    """How to final-fit a selected CV run: config flags, epochs, cap. Raises SystemExit for ensembles / prompting."""
    m = re.fullmatch(r"cv_(mmbert|qlora|indicbertv2|xlmr_large)_(r\d)", exp_id)
    if not m:
        raise SystemExit(f"{exp_id} was selected: ensembles and prompted LLMs are not trained by final_fit.py; "
                         "fit each trained member with final_fit.py and write an ensemble.json, or host the prompt")
    model, recipe = m.groups()
    flags = f"--config configs/cv_mmbert_{recipe}.yaml" if model == "mmbert" else f"--config configs/cv_{model}.yaml"
    if model != "mmbert" and recipe != "r0":
        flags += f" --recipe-from configs/cv_mmbert_{recipe}.yaml"
    cap = (summary.get("recipe") or {}).get("extra_max_rows")
    if cap is not None:
        flags += f" --extra-max-rows {cap}"
    epochs = summary.get("median_best_epoch")
    if epochs is None:
        raise SystemExit(f"results/cv/{exp_id}_summary.json has no median_best_epoch")
    return {"exp_id": exp_id, "model": model, "recipe": recipe, "flags": flags, "epochs": float(epochs), "cap": cap}


def final_minutes(sp: dict, model: str, recipe: str, cap, epochs: float) -> float:
    rr = rows(recipe)
    extra = sum(r["extra"] for r in rr.values()) / len(rr)
    extra = extra if cap is None else min(extra, cap)
    two_stage = any(r["stage1"] for r in rr.values())
    pool, total = sum(r["val"] for r in rr.values()), labelled_total()
    mins = OVERHEAD_KERNEL
    for a in (pool, total):  # test check (train + val), then all labelled comments
        train, stage1 = (a, extra) if two_stage else (a + extra, 0)
        if model == "qlora":
            mins += OVERHEAD_BIG + ((epochs * train + stage1) * sp["qlora_train"]) / 60
        else:
            s = sp["mmbert"] if model == "mmbert" else sp.get(model, sp["mmbert"])
            mins += OVERHEAD_ENC + (epochs * train + stage1) * s / 60
    return mins + 2 * 538 * sp["qlora_eval"] / 60 if model == "qlora" else mins


def plan(recipe_arg: str | None = None) -> dict:
    sp = speeds()
    best, best_src = best_recipe(recipe_arg)
    jobs = []
    # Stage 0: safety-net model
    e0 = safety_epochs()
    n_all = labelled_total()
    jobs.append(job("stage0-safety", "0", [f"python scripts/final_fit.py --config configs/cv_mmbert_r0.yaml --mode all "
                                           f"--epochs {e0:g} --safety-net --save-model-dir outputs/models"],
                    OVERHEAD_KERNEL + OVERHEAD_ENC + n_all * e0 * sp["mmbert"] / 60,
                    f"Stage 0: safety-net mmBERT R0 on all {n_all} labelled comments, {e0:g} epochs (best epoch of "
                    "results/e2_mmbert.json); saved as outputs/models/cv_mmbert_r0_safetynet"))
    # Stage A
    per_recipe = {rc: (sum(enc_minutes(sp["mmbert"], r, ENC_EPOCHS_EXPECTED) for r in rows(rc).values()),
                       sum(enc_minutes(sp["mmbert"], r, ENC_EPOCHS_MAX) for r in rows(rc).values())) for rc in RECIPES}
    jobs.append(job("cv-a", "A", [f"python -m terralens.models.encoder --config configs/cv_mmbert_{rc}.yaml "
                                  "--fold {fold}" for rc in RECIPES],
                    OVERHEAD_KERNEL + sum(v[0] for v in per_recipe.values()),
                    "Stage A: mmBERT-base, recipes R0-R5, 5 folds each (30 runs)", folds=FOLDS,
                    worst=OVERHEAD_KERNEL + sum(v[1] for v in per_recipe.values()),
                    per_recipe_minutes={rc: [round(v[0]), round(v[1])] for rc, v in per_recipe.items()}))
    # Stage C
    pool = sum(r["val"] for r in rows("r0").values())
    jobs.append(job("cv-c", "C", [f"python -m terralens.models.llm_prompt --config configs/cv_qwen3_8b_{k}.yaml "
                                  "--cv-folds data/splits/cv_folds.csv" for k in ("0shot", "5shot")],
                    OVERHEAD_KERNEL + 2 * OVERHEAD_BIG + pool * (sp["qwen8b_0shot"] + sp["qwen8b_5shot"]) / 60,
                    f"Stage C: prompted Qwen3-8B 0-shot and 5-shot over the CV pool ({pool} comments)", pip=QPIP))
    # Stage B
    sb = {rc: stage_b(sp, rc) for rc in RECIPES}
    b0 = sb["r0"]
    jobs.append(job("cv-b-r0", "B", [qlora_cmd("r0", b0["extra_max_rows"])], b0["minutes"],
                    "Stage B: QLoRA Qwen3-4B, R0, max_length 192" + ("; " + "; ".join(b0["steps"]) if b0["steps"] else ""),
                    folds=b0["folds"], pip=QPIP, budget_steps=b0["steps"]))
    if best is None:
        worst = max(sb[rc]["minutes"] for rc in RECIPES if rc != "r0")
        jobs.append(job("cv-b-best", "B", [], worst, "Stage B: QLoRA with the best Stage-A recipe; estimate = the "
                        "most expensive recipe after the 240-minute rule", available=False,
                        needs="results/cv/selection_stage_a.json (aggregate Stage A first)"))
    elif best == "r0":
        jobs.append(job("cv-b-best", "B", [], 0, "Stage A chose R0: already covered by cv-b-r0", available=False,
                        needs="nothing: skip this job"))
    else:
        bb = sb[best]
        jobs.append(job("cv-b-best", "B", [qlora_cmd(best, bb["extra_max_rows"])], bb["minutes"],
                        f"Stage B: QLoRA Qwen3-4B with the best Stage-A recipe {best}"
                        + ("; " + "; ".join(bb["steps"]) if bb["steps"] else ""), folds=bb["folds"], pip=QPIP,
                        budget_steps=bb["steps"], recipe=best, extra_max_rows=bb["extra_max_rows"]))
    # Final: test check + final fit of the selected system
    sel = _load(RES / "cv" / "selection_final.json")
    fs, why_not = None, None
    if sel.get("chosen"):
        try:
            fs = final_spec(sel["chosen"], _load(RES / "cv" / f"{sel['chosen']}_summary.json"))
        except SystemExit as e:  # ensemble or prompted LLM selected: no single final_fit.py job
            why_not = str(e)
    if fs:
        cmds = [f"python scripts/final_fit.py {fs['flags']} --epochs {fs['epochs']:g} --mode test-check",
                f"python scripts/final_fit.py {fs['flags']} --epochs {fs['epochs']:g} --mode all "
                "--save-model-dir outputs/models"]
        jobs.append(job("final", "final", cmds, final_minutes(sp, fs["model"], fs["recipe"], fs["cap"], fs["epochs"]),
                        f"test check, then final fit of {fs['exp_id']} ({fs['epochs']:g} epochs)",
                        pip=QPIP if fs["model"] == "qlora" else None,
                        include=[f"results/cv/{fs['exp_id']}_summary.json"]))
    elif why_not:
        jobs.append(job("final", "final", [], 0, f"selected {sel['chosen']}: {why_not}", available=False,
                        needs="a single trained run as the final selection (see the note)"))
    else:
        rc = best or max(RECIPES, key=lambda r: sb[r]["minutes"])
        est = final_minutes(sp, "qlora", rc, sb[rc]["extra_max_rows"], QLORA_EPOCHS)
        jobs.append(job("final", "final", [], est, "test check, then final fit of the selected system; estimate = "
                        f"QLoRA with recipe {rc}, 2 epochs (an mmBERT final fit takes ~10 min)", available=False,
                        needs="results/cv/selection_final.json (aggregate every CV run first)"))
    # Scoped final: mmBERT with the Stage A recipe (the free CPU host can only serve an encoder in time),
    # test check once with seed 42, then fits on all labelled comments with seeds 42, 43 and 44
    if best:
        exp_a = f"cv_mmbert_{best}"
        fa = final_spec(exp_a, _load(RES / "cv" / f"{exp_a}_summary.json"))
        base = f"python scripts/final_fit.py {fa['flags']} --epochs {fa['epochs']:g}"
        cmds = [f"{base} --seed 42 --mode test-check"] + [
            f"{base} --seed {s} --mode all --save-model-dir outputs/models" for s in FINAL_SEEDS]
        one = final_minutes(sp, "mmbert", best, fa["cap"], fa["epochs"]) - OVERHEAD_KERNEL
        jobs.append(job(f"final-mmbert-{best}", "final", cmds, OVERHEAD_KERNEL + one * (1 + len(FINAL_SEEDS)) / 2,
                        f"test check (seed 42), then final fits of {exp_a} with seeds "
                        f"{', '.join(map(str, FINAL_SEEDS))} ({fa['epochs']:g} epochs)",
                        include=[f"results/cv/{exp_a}_summary.json"]))
    # Distillation (R20): mmBERT R5 student with the prompted Qwen3-8B 5-shot OOF probabilities as teacher, 5 folds
    if DISTILL_TEACHER.exists():
        jobs.append(job("cv-distill", "D", ["python -m terralens.models.encoder --config configs/cv_mmbert_r5_distill.yaml "
                                            "--fold {fold}"],
                        OVERHEAD_KERNEL + per_recipe["r5"][0], "mmBERT R5 distilled from prompted Qwen3-8B 5-shot "
                        "(alpha 0.5), 5 folds; compared with cv_mmbert_r5", folds=FOLDS,
                        worst=OVERHEAD_KERNEL + per_recipe["r5"][1], include=[DISTILL_TEACHER.relative_to(ROOT).as_posix()]))
    else:
        jobs.append(job("cv-distill", "D", [], OVERHEAD_KERNEL + per_recipe["r5"][0], "mmBERT R5 distilled from "
                        "prompted Qwen3-8B 5-shot", available=False,
                        needs=f"{DISTILL_TEACHER.relative_to(ROOT).as_posix()} (python scripts/make_teacher_probs.py)"))
    total = sum(j["estimated_gpu_minutes"] for j in jobs)
    opt = [
        job("cv-c-gemma", "C", ["python -m terralens.models.llm_prompt --config configs/cv_gemma3_12b_0shot.yaml "
                                "--cv-folds data/splits/cv_folds.csv"],
            OVERHEAD_KERNEL + OVERHEAD_BIG + pool * sp["gemma12b_0shot"] / 60, "optional: Gemma 3 12B 0-shot (slow)",
            pip=QPIP),
    ]
    return {"experiment_id": "launch_plan", "script": "scripts/cv_plan.py", "seed": None,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "note": "all minutes are estimated, not measured", "best_recipe": best, "best_recipe_source": best_src,
            "stage_b_limit_minutes": STAGE_B_LIMIT, "total_target_minutes": TOTAL_TARGET,
            "stage_b_by_recipe": {rc: {**v, "minutes": round(v["minutes"])} for rc, v in sb.items()},
            "speeds_seconds_per_row": {k: round(v, 5) if isinstance(v, float) else v for k, v in sp.items()},
            "assumptions": {"encoder_epochs_expected": ENC_EPOCHS_EXPECTED, "encoder_epochs_max": ENC_EPOCHS_MAX,
                            "qlora_epochs": QLORA_EPOCHS, "qlora_evaluations": QLORA_EVALS,
                            "overhead_minutes": {"encoder_command": OVERHEAD_ENC, "qlora_or_llm_command": OVERHEAD_BIG,
                                                 "kernel": OVERHEAD_KERNEL},
                            "xlmr_large_vs_base_speed": XLMR_LARGE_FACTOR},
            "order": ["dataset", *[j["name"] for j in jobs]], "jobs": jobs, "optional_jobs": opt,
            "total_estimated_gpu_minutes": round(total)}


def find_job(name: str, recipe: str | None = None) -> dict:
    pl = plan(recipe)
    for j in pl["jobs"] + pl["optional_jobs"]:
        if j["name"] == name:
            return j
    raise SystemExit(f"no job {name!r}; jobs: {[j['name'] for j in pl['jobs'] + pl['optional_jobs']]}")


STEPS_BEFORE = {
    "cv-b-best": ["python scripts/aggregate_cv.py --exp-id " + " ".join(STAGE_A_IDS) + " --select --group stage_a"],
    "final": ["python scripts/aggregate_cv.py --all --select --group final"],
}


def print_plan(recipe: str | None = None, write: bool = True) -> dict:
    pl = plan(recipe)
    print("Launch order (all GPU minutes are estimated; run each line as shown):\n")
    print("0. Upload the current data and folds (required, no GPU):\n   python scripts/kaggle_jobs.py dataset "
          "--message \"cv folds\"\n")
    for i, j in enumerate(pl["jobs"], 1):
        worst = f", worst case {j['estimated_gpu_minutes_worst']}" if j.get("estimated_gpu_minutes_worst") else ""
        print(f"{i}. [{j['stage']}] {j['name']}: ~{j['estimated_gpu_minutes']} GPU min{worst}. {j['note']}")
        for c in STEPS_BEFORE.get(j["name"], []):
            print(f"   first (CPU, after fetching the earlier jobs): {c}")
        print(f"   {j['push']}")
        if not j["available"]:
            print(f"   (needs {j['needs']}; push-plan refuses until then)")
        print(f"   when it has finished: {j['fetch']}\n")
    t = pl["total_estimated_gpu_minutes"]
    print(f"Total: ~{t} GPU min (~{t / 60:.1f} h); target {TOTAL_TARGET} min. Best Stage-A recipe: "
          f"{pl['best_recipe'] or 'not known yet'} ({pl['best_recipe_source']}).")
    print(f"Stage B budget rule (<= {STAGE_B_LIMIT} GPU min per recipe):")
    for rc, v in pl["stage_b_by_recipe"].items():
        how = "; ".join(v["steps"]) if v["steps"] else "5 folds fit"
        print(f"  {rc}: ~{v['minutes']} min, folds {v['folds']}, extra_max_rows {v['extra_max_rows']} ({how})")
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
    p.add_argument("--recipe", default=None, help="pretend Stage A chose this recipe (planning only)")
    p.add_argument("--limit", type=int, default=None, help="dry run: print only, write nothing")
    args = p.parse_args(argv)
    print_plan(args.recipe, write=not args.limit)


if __name__ == "__main__":
    main()
