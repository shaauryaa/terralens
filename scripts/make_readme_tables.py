"""Write the results block of README.md from results/*.json only (no other source of numbers).

The block sits between the markers ``<!-- results:start -->`` and ``<!-- results:end -->`` and holds
    1. Cross-validation (5 video-grouped folds of train + val): pooled out-of-fold Macro F1 [video-bootstrap 95% CI],
       Against F1, balanced-prior Macro F1, selection score and Macro F1 per language, from
       results/cv/<exp_id>_summary.json; the chosen system from results/cv/selection_final.json (else
       selection_stage_a.json). Planned systems without a summary file are shown as "pending".
    2. Test check (results/final_test_check.json), scored once; "pending" until it exists. If the test-checked
       system is not the CV-selected one, the block says so. The hybrid LLM-vote row comes from
       results/hybrid_test_check.json, with its annotator-overlap caveat.
    3. The earlier fixed-split comparison (results/e0_* to e4_*.json): validation and test Macro F1.
    4. Delivery checks (results/delivery_check_*.json from scripts/check_delivery.py): Id preservation on the
       adversarial 1,000-row mock file (objective O6) and LOCAL CPU timings of the command line and the web app's
       /api/predict-file; the hosted app's file-job time (O7) from results/hosted_check_*.json
       (scripts/check_space.py --results-json) for the same model and CPU thread count, else "not measured".

Usage:
    python scripts/make_readme_tables.py
    python scripts/make_readme_tables.py --limit 3      # dry run: print the block (first 3 CV rows), do not write
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
README = ROOT / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"
SEED = 42  # no randomness here; kept for the project convention

PLANNED_CV = [
    ("cv_mmbert_r0", "mmBERT base, R0: YouTube comments only"),
    ("cv_mmbert_r1", "mmBERT base, R1: + up to 1,500 extra rows (25/10/65 class mix)"),
    ("cv_mmbert_r2", "mmBERT base, R2: + up to 600 extra Against rows"),
    ("cv_mmbert_r3", "mmBERT base, R3: + all extra data, loss weight 0.3"),
    ("cv_mmbert_r4", "mmBERT base, R4: 1 epoch on extra data, then YouTube only"),
    ("cv_mmbert_r5", "mmBERT base, R5: + all extra data except Kaggle \"Anti\" tweets"),
    ("cv_mmbert_r5_distill", "mmBERT base, R5 + label-level distillation from Qwen3-8B 5-shot (alpha 0.5)"),
    ("cv_qwen3_8b_0shot", "Qwen3-8B 4-bit, zero-shot prompt (no training)"),
    ("cv_qwen3_8b_5shot", "Qwen3-8B 4-bit, 5-shot prompt (no training)"),
    ("cv_qlora_r5", "QLoRA Qwen3-4B, R5"),
    ("ens_mmbert_qlora_nested", "mmBERT R5 + QLoRA R5, probability average, weights chosen on the other folds"),
    ("ens3_nested", "mmBERT R5 + QLoRA R5 + Qwen3-8B 5-shot, weights chosen on the other folds"),
    ("ens_mmbert_qlora_mean", "mmBERT R5 + QLoRA R5, equal weights (not a selection candidate)"),
    ("ens3_mean", "mmBERT R5 + QLoRA R5 + Qwen3-8B 5-shot, equal weights (not a selection candidate)"),
]
FIXED_SPLIT = [
    ("e0_majority", "E0", "Majority class (floor)"),
    ("e1_qwen3_8b_0shot", "E1", "Qwen3-8B, zero-shot"),
    ("e1_qwen3_8b_5shot", "E1", "Qwen3-8B, 5-shot"),
    ("e1_gemma3_12b_0shot", "E1", "Gemma 3 12B, zero-shot"),
    ("e1_gemma3_12b_5shot", "E1", "Gemma 3 12B, 5-shot"),
    ("e2_xlmr", "E2", "XLM-R base"),
    ("e2_muril", "E2", "MuRIL base"),
    ("e2_indicbertv2", "E2", "IndicBERT v2"),
    ("e2_mmbert", "E2", "mmBERT base"),
    ("e3_best_plus_b", "E3", "mmBERT + translated (B)"),
    ("e3_best_plus_bcd", "E3", "mmBERT + B + romanised + synthetic"),
    ("e4_qlora", "E4", "QLoRA Qwen3-4B"),
]
PENDING = "pending"


def read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def f3(x) -> str:
    return PENDING if x is None else f"{x:.3f}"


def with_ci(value, ci) -> str:
    if value is None:
        return PENDING
    return f"{value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else f"{value:.3f}"


def lang(m: dict, k: str):
    return ((m.get("by_lang") or {}).get(k) or {}).get("macro_f1")


def folds(s: dict) -> str:
    f = sorted(s.get("folds_present") or [])
    if not f:
        return PENDING
    return f"{f[0]}-{f[-1]}" if f == list(range(f[0], f[-1] + 1)) and len(f) > 1 else ",".join(map(str, f))


def cv_rows(results: Path) -> tuple[list[list[str]], str | None]:
    cv = results / "cv"
    planned = dict(PLANNED_CV)
    found = {p.stem[: -len("_summary")]: p for p in sorted(cv.glob("*_summary.json"))}
    order = [e for e, _ in PLANNED_CV] + sorted(e for e in found if e not in planned)
    sel = read(cv / "selection_final.json") or read(cv / "selection_stage_a.json") or {}
    chosen = sel.get("chosen")
    rows = []
    for e in order:
        s = read(found[e]) if e in found else None
        if s and s.get("dry_run"):
            s = None
        name = planned.get(e) or (s or {}).get("model_name") or e
        if s is None:
            rows.append([f"`{e}`", name] + [PENDING] * 7)
            continue
        p = s["pooled"]
        ci = (p.get("ci95_video") or {}).get("macro_f1")
        mark = " (selected)" if e == chosen else ""
        rows.append([f"`{e}`{mark}", name, with_ci(p["macro_f1"], ci), f3(p.get("against_f1")),
                     f3((s.get("balanced_prior") or {}).get("mean")), f3(s.get("selection_score")),
                     f3(lang(p, "hi")), f3(lang(p, "bn")), folds(s)])
    return rows, chosen


def tested_system(results: Path) -> str | None:
    d = read(results / "final_test_check.json") or {}
    return (d.get("config") or {}).get("exp_id") or d.get("exp_id_base")


def test_rows(results: Path) -> list[list[str]]:
    d = read(results / "final_test_check.json")
    m = (d or {}).get("test")
    if not m:
        return [["selected system", PENDING, PENDING, PENDING, PENDING, PENDING, PENDING]]
    ci = m.get("ci95") or {}
    name = tested_system(results) or d.get("experiment_id", "selected system")
    rows = [[f"`{name}`", with_ci(m["macro_f1"], ci.get("macro_f1")), with_ci(m.get("against_f1"), ci.get("against_f1")),
             f3(m.get("accuracy")), f3(lang(m, "hi")), f3(lang(m, "bn")),
             f3((m.get("balanced_prior") or {}).get("mean"))]]
    h = read(results / "hybrid_test_check.json") or {}
    for v in (h.get("variants") or {}).values():
        hm = v.get("hybrid") or {}
        if "macro_f1" not in hm:
            continue
        hci = hm.get("bootstrap_ci") or {}
        by = (hm.get("by_group") or {}).get("macro_f1") or {}
        rows.append([f"`{h.get('local_model', name)}` + {v.get('model', 'LLM')} vote (0.7 / 0.3) *",
                     with_ci(hm["macro_f1"], hci.get("macro_f1")), with_ci(hm.get("against_f1"), hci.get("against_f1")),
                     f3(hm.get("accuracy")), f3(by.get("hi")), f3(by.get("bn")),
                     f3((hm.get("balanced_prior") or {}).get("mean"))])
    return rows


def fixed_rows(results: Path) -> list[list[str]]:
    rows = []
    for e, code, name in FIXED_SPLIT:
        d = read(results / f"{e}.json")
        v, t = (d or {}).get("val") or {}, (d or {}).get("test") or {}
        rows.append([code, name, f3(v.get("macro_f1")), with_ci(t.get("macro_f1"), (t.get("ci95") or {}).get("macro_f1")),
                     f3(t.get("against_f1"))])
    return rows


def hosted_checks(results: Path) -> list[dict]:
    """Hosted-app checks (results/hosted_check_*.json from scripts/check_space.py --results-json) that passed."""
    out = []
    for path in sorted(results.glob("hosted_check_*.json")):
        d = read(path) or {}
        if d.get("checks_passed") and d.get("predict_file_seconds") is not None:
            out.append(d)
    return out


def hosted_cell(model: str, threads, hosted: list[dict]) -> str:
    """Hosted file-job time for the same model name and CPU thread count, else "not measured"."""
    for h in hosted:
        if Path(str(model)).name == h.get("model") and threads == h.get("cpu_threads"):
            return f"{h['predict_file_seconds']} s"
    return "not measured"


def delivery_rows(results: Path) -> list[list[str]]:
    rows = []
    hosted = hosted_checks(results)
    for path in sorted(results.glob("delivery_check_*.json")):
        d = read(path) or {}
        cli, app = d.get("cli") or {}, d.get("app_local") or {}
        if not cli or not app:
            continue
        ok = "yes" if d.get("o6_met") else "no"
        cfg = d.get("config") or {}
        rows.append([f"`{cfg.get('model', path.stem)}`", str(cfg.get("cpu_threads", PENDING)),
                     str(cli.get("rows_in", PENDING)),
                     f"{d.get('o6_ids_preserved_pct', PENDING)}% ({ok})",
                     "yes" if app.get("identical_to_cli_file") else "no",
                     f"{cli.get('seconds', PENDING)} s", f"{app.get('seconds', PENDING)} s",
                     hosted_cell(cfg.get("model", ""), cfg.get("cpu_threads"), hosted)])
    return rows


def table(head: list[str], rows: list[list[str]], right_from: int) -> list[str]:
    align = ["---" if i < right_from else "---:" for i in range(len(head))]
    return ["| " + " | ".join(head) + " |", "| " + " | ".join(align) + " |"] + ["| " + " | ".join(r) + " |" for r in rows]


def build_block(results: Path = RESULTS, limit: int | None = None) -> str:
    cv, chosen = cv_rows(results)
    if limit:
        cv = cv[:limit]
    lines = [START, "", "*Generated by `scripts/make_readme_tables.py` from `results/`; do not edit by hand.*", "",
             "**Cross-validation** (5 video-grouped folds of train + val; pooled out-of-fold predictions; 95% CI from "
             "1,000 video-bootstrap draws). Selection score = mean of pooled and balanced-prior Macro F1. Full report: "
             "[reports/cv_results.md](reports/cv_results.md).", ""]
    lines += table(["System", "Model and data recipe", "Macro F1 [95% CI]", "Against F1", "Balanced-prior Macro F1",
                    "Selection score", "Hindi Macro F1", "Bengali Macro F1", "Folds"], cv, 2)
    lines += ["", f"Selected system: {f'`{chosen}`' if chosen else PENDING}.", ""]
    tested = tested_system(results)
    if tested and chosen and tested != chosen:
        lines += [f"**Test check** (the untouched test split: 538 comments, 10 videos; scored once per final "
                  f"configuration) of `{tested}`, trained on train + val. The CV-selected system `{chosen}` has no "
                  f"test check.", ""]
    else:
        lines += ["**Test check** of the selected system (the untouched test split: 538 comments, 10 videos; "
                  "scored once):", ""]
    trows = test_rows(results)
    lines += table(["System", "Macro F1 [95% CI]", "Against F1 [95% CI]", "Accuracy", "Hindi Macro F1",
                    "Bengali Macro F1", "Balanced-prior Macro F1"], trows, 1)
    if len(trows) > 1:
        lines += ["", "\\* Optimistic: the voting LLM (gemini-3.5-flash-lite) was also one of the two annotators that "
                  "produced the gold labels, so this row is not a clean held-out estimate "
                  "(`results/hybrid_test_check.json`). The 0.7 / 0.3 rule was fixed before the check, not tuned."]
    lines += ["", "**Earlier fixed-split comparison** (train / val / test split; models chosen on validation; full "
              "tables in [reports/results.md](reports/results.md)):", ""]
    lines += table(["Exp", "System", "Val Macro F1", "Test Macro F1 [95% CI]", "Test Against F1"], fixed_rows(results), 2)
    delivery = delivery_rows(results)
    if delivery:
        hosted = hosted_checks(results)
        note = ""
        if hosted:
            h = hosted[0]
            note = (f" The hosted column is the deployed web app ({h.get('cpu_threads')} vCPU, LLM vote "
                    f"{h.get('llm')}): upload, file job and download of the same file, timed from the client "
                    f"(`scripts/check_space.py`, `results/{h.get('experiment_id')}.json`; "
                    f"{h.get('label_differences_vs_local')} labels differ from the local run).")
        lines += ["", "**Delivery checks** on the adversarial 1,000-row mock file (odd and duplicated Ids, empty "
                  "comments; `scripts/check_delivery.py`). Command-line and web-app timings are LOCAL laptop CPU "
                  "timings with the model already loaded; 2 CPU threads mimic a 2-vCPU host." + note +
                  " No accuracy is shown: the mock comments can be in the model's training data.", ""]
        lines += table(["Model", "CPU threads", "Rows", "Ids kept exactly, in order (O6)",
                        "Web app file = command-line file", "Command line, local CPU", "Web app file job, local CPU",
                        "Hosted app (O7)"],
                       delivery, 1)
    lines += ["", END]
    return "\n".join(lines)


def replace_block(text: str, block: str) -> str:
    if START not in text or END not in text:
        raise ValueError(f"README has no {START} ... {END} block")
    head, rest = text.split(START, 1)
    return head + block + rest.split(END, 1)[1]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, default=None, help="dry run: print the block with the first N CV rows")
    args = p.parse_args(argv)
    block = build_block(limit=args.limit)
    if args.limit:
        print(block)
        return
    README.write_text(replace_block(README.read_text(encoding="utf-8"), block), encoding="utf-8")
    print(f"wrote the results block of {README.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
