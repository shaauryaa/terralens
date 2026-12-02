"""Summaries of CV runs (pooled out-of-fold predictions), pairwise comparisons, selection and the Markdown report.

Used by scripts/aggregate_cv.py and scripts/ensemble_cv.py. Every number in reports/cv_results.md comes from the
JSON files written here (results/cv/<exp_id>_summary.json, results/cv/selection_<group>.json).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from terralens import LABELS
from terralens.cv import (MIN_FOLD_WINS, MIN_GAIN, N_BOOT, SELECTION_RULE, balanced_prior_macro_f1, beats,
                          fold_wins, paired_difference, reweighted_macro_f1, select, selection_score,
                          video_bootstrap)
from terralens.evaluate import metrics_json
from terralens.reporting import now

ROOT = Path(__file__).resolve().parents[2]


def rel(path) -> str:
    """Repo-relative posix path when inside the repo, else the full path."""
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def dirs(dry_run: bool = False) -> tuple[Path, Path]:
    """(fold/summary JSON dir, OOF prediction dir)."""
    base = ROOT / "outputs" / "dryrun" if dry_run else ROOT / "results"
    return base / "cv", base / "predictions" / "cv"


def fold_files(exp_id: str, folder: Path, suffix: str) -> list[Path]:
    """<exp_id>_fold<K>.<suffix> files (exact exp_id, so cv_mmbert_r1 does not pick up cv_mmbert_r1x)."""
    out = []
    for f in sorted(Path(folder).glob(f"{exp_id}_fold*.{suffix}")):
        tail = f.stem[len(exp_id) + len("_fold"):]
        if tail.isdigit():
            out.append(f)
    return out


def load_oof(exp_id: str, pred_dir: Path, limit: int | None = None) -> pd.DataFrame:
    files = fold_files(exp_id, pred_dir, "csv")
    if not files:
        raise FileNotFoundError(f"no OOF files {exp_id}_fold*.csv in {pred_dir}")
    frames = [pd.read_csv(f, dtype={"id": str, "video_id": str}, keep_default_na=False) for f in files]
    if limit:
        frames = [f.head(limit) for f in frames]
    df = pd.concat(frames, ignore_index=True)
    if df["id"].duplicated().any():
        raise ValueError(f"{exp_id}: an id appears in more than one OOF file")
    return df


def load_fold_jsons(exp_id: str, cv_dir: Path) -> list[dict]:
    return [json.loads(f.read_text(encoding="utf-8")) for f in fold_files(exp_id, cv_dir, "json")]


def prob_matrix(oof: pd.DataFrame) -> np.ndarray:
    return oof[[f"prob_{lab}" for lab in LABELS]].to_numpy(dtype=float)


def summarise(exp_id: str, oof: pd.DataFrame, fold_jsons: list[dict], n_boot: int = N_BOOT,
              seed: int = 42) -> dict:
    gold, pred = oof["gold"].tolist(), oof["pred"].tolist()
    pooled = metrics_json(gold, pred, {"lang": oof["lang"].tolist(), "script": oof["script"].tolist()},
                          n_boot=0, seed=seed)
    pooled.pop("ci95", None)
    pooled["ci95_video"] = video_bootstrap(gold, pred, oof["video_id"].tolist(), n_boot, seed)
    per_fold = {}
    for k, g in oof.groupby("fold", sort=True):
        m = metrics_json(g["gold"].tolist(), g["pred"].tolist(), n_boot=0)
        per_fold[str(k)] = {"n": int(len(g)), "macro_f1": m["macro_f1"], "against_f1": m["against_f1"],
                            "accuracy": m["accuracy"]}
    mf = [v["macro_f1"] for v in per_fold.values()]
    af = [v["against_f1"] for v in per_fold.values()]
    bal = balanced_prior_macro_f1(gold, pred, n_boot, seed)
    by_fold = {int(j["fold"]): j for j in fold_jsons}
    best_epochs = {str(k): by_fold[k].get("best_epoch") for k in sorted(by_fold)}
    be = [v for v in best_epochs.values() if v is not None]
    gaps = {str(k): (by_fold[k].get("best") or {}).get("loss_gap") for k in sorted(by_fold)}
    gv = [v for v in gaps.values() if v is not None]
    first = fold_jsons[0] if fold_jsons else {}
    train_rows = [(j.get("data") or {}).get("train") for j in fold_jsons if (j.get("data") or {}).get("train")]
    return {
        "experiment_id": f"{exp_id}_summary", "kind": "cv_summary", "exp_id": exp_id, "timestamp": now(),
        "seed": seed, "model_kind": first.get("model_kind"),
        "model_name": (first.get("config") or {}).get("model_name"),
        "recipe": first.get("recipe") or {}, "cost": first.get("cost"), "members": first.get("members"),
        "folds_present": sorted(int(k) for k in per_fold), "n_folds": first.get("n_folds"),
        "dry_run": any(j.get("dry_run_limit") for j in fold_jsons),
        "n": int(len(oof)), "n_videos": int(oof["video_id"].nunique()),
        "pooled": pooled,
        "balanced_prior": bal,
        "balanced_reweighted_macro_f1": round(reweighted_macro_f1(gold, pred), 4),
        "selection_score": selection_score(pooled["macro_f1"], bal["mean"]),
        "selection_rule": SELECTION_RULE,
        "per_fold": per_fold,
        "fold_macro_f1_mean": round(float(np.mean(mf)), 4), "fold_macro_f1_sd": round(float(np.std(mf, ddof=1)), 4)
        if len(mf) > 1 else 0.0,
        "fold_against_f1_mean": round(float(np.mean(af)), 4),
        "fold_against_f1_sd": round(float(np.std(af, ddof=1)), 4) if len(af) > 1 else 0.0,
        "best_epoch_by_fold": best_epochs,
        "median_best_epoch": float(np.median(be)) if be else None,
        "loss_gap_at_best_by_fold": gaps,
        "loss_gap_at_best_mean": round(float(np.mean(gv)), 4) if gv else None,
        "loss_gap_note": "validation loss minus running train loss at the best evaluation point, same class-weighted "
                         "criterion; a large positive gap means the model fits its training rows much better than "
                         "unseen videos (overfitting indicator)",
        "train_rows_mean": round(float(np.mean(train_rows)), 1) if train_rows else None,
        "fold_json_files": [f"{exp_id}_fold{k}.json" for k in sorted(by_fold)],
    }


def common_selection_score(gold, pred, n_boot: int = N_BOOT, seed: int = 42) -> float:
    from terralens.evaluate import macro_f1

    return selection_score(macro_f1(list(gold), list(pred)), balanced_prior_macro_f1(gold, pred, n_boot, seed)["mean"])


def compare_oof(oof_a: pd.DataFrame, oof_b: pd.DataFrame, score_a: float | None = None,
                score_b: float | None = None, n_boot: int = N_BOOT, seed: int = 42) -> dict:
    """Paired comparison of two runs on the comments both have OOF predictions for. The selection scores are
    recomputed on those common comments when the two runs do not cover exactly the same comments (or when no score
    is given), so partial runs (e.g. 3 of 5 folds) are compared like for like."""
    m = oof_a[["id", "gold", "video_id", "fold", "pred"]].merge(oof_b[["id", "pred"]], on="id", suffixes=("_a", "_b"))
    same = len(m) == len(oof_a) == len(oof_b)
    if score_a is None or score_b is None or not same:
        score_a = common_selection_score(m["gold"], m["pred_a"], n_boot, seed)
        score_b = common_selection_score(m["gold"], m["pred_b"], n_boot, seed)
    paired = paired_difference(m["gold"], m["pred_a"], m["pred_b"], m["video_id"], n_boot, seed)
    wins = fold_wins(m["gold"], m["pred_a"], m["pred_b"], m["fold"])
    ok, why = beats(score_a, score_b, paired, wins)
    return {"n_common": int(len(m)), "same_comments": bool(same), "score_a": round(float(score_a), 4),
            "score_b": round(float(score_b), 4), "score_diff": round(float(score_a) - float(score_b), 4),
            "paired": paired, "fold_wins": wins, "beats": ok, "reason": why}


def run_selection(summaries: dict[str, dict], oofs: dict[str, pd.DataFrame], group: str, n_boot: int = N_BOOT,
                  seed: int = 42) -> dict:
    cands = [{"exp_id": e, "selection_score": s["selection_score"], "cost": s.get("cost") or 0}
             for e, s in summaries.items()]
    comparisons = {}

    def compare(a, b):
        key = f"{a['exp_id']} vs {b['exp_id']}"
        res = compare_oof(oofs[a["exp_id"]], oofs[b["exp_id"]], a["selection_score"], b["selection_score"], n_boot,
                          seed)
        comparisons[key] = res
        return res["beats"], res["reason"]

    sel = select(cands, compare)
    return {"experiment_id": f"selection_{group}", "kind": "cv_selection", "timestamp": now(), "seed": seed,
            "group": group, "rule": SELECTION_RULE, "min_gain": MIN_GAIN, "min_fold_wins": MIN_FOLD_WINS,
            "candidates": cands, **sel, "comparisons": comparisons}


def _fmt(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def render_report(summaries: list[dict], selections: list[dict]) -> str:
    """reports/cv_results.md, from summary and selection JSONs only."""
    rows = sorted(summaries, key=lambda s: -s["selection_score"])
    lines = [
        "# Cross-validation results",
        "",
        "Generated by `scripts/aggregate_cv.py` from `results/cv/*_summary.json` and `results/cv/selection_*.json`;"
        " do not edit by hand.",
        "",
        "5-fold video-grouped CV on the train + val pool (`data/splits/cv_folds.csv`); the test split is not used. "
        "All scores are on pooled out-of-fold (OOF) predictions. CIs resample videos (1,000 draws). "
        "Balanced prior = Macro F1 after resampling the OOF rows to a 33/33/33 class mix (1,000 draws).",
        "",
        f"**Selection rule.** {SELECTION_RULE}",
        "",
        "| exp_id | model | folds | n | Macro F1 [95% CI] | Against F1 [95% CI] | Accuracy | Balanced prior | "
        "Selection score | Fold Macro F1 mean ± sd | Median best epoch | Loss gap at best | Cost |",
        "|---|---|---:|---:|---|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for s in rows:
        p, ci = s["pooled"], s["pooled"]["ci95_video"]
        model = s.get("model_name") or s.get("model_kind") or ""
        if s.get("members"):
            model = "ensemble: " + " + ".join(s["members"])
        lines.append(
            f"| {s['exp_id']}{' (dry run)' if s.get('dry_run') else ''} | {model} | {len(s['folds_present'])} | "
            f"{s['n']} | {_fmt(p['macro_f1'])} [{_fmt(ci['macro_f1'][0])}, {_fmt(ci['macro_f1'][1])}] | "
            f"{_fmt(p['against_f1'])} [{_fmt(ci['against_f1'][0])}, {_fmt(ci['against_f1'][1])}] | "
            f"{_fmt(p['accuracy'])} | {_fmt(s['balanced_prior']['mean'])} | **{_fmt(s['selection_score'])}** | "
            f"{_fmt(s['fold_macro_f1_mean'])} ± {_fmt(s['fold_macro_f1_sd'])} | "
            f"{s['median_best_epoch'] if s['median_best_epoch'] is not None else 'n/a'} | "
            f"{_fmt(s['loss_gap_at_best_mean'])} | {s.get('cost') if s.get('cost') is not None else 'n/a'} |")
    lines += ["", "## Per language and script (pooled OOF Macro F1)", "",
              "| exp_id | hi | bn | bengali | devanagari | latin | mixed |", "|---|---:|---:|---:|---:|---:|---:|"]
    for s in rows:
        bl, bs = s["pooled"].get("by_lang", {}), s["pooled"].get("by_script", {})
        cell = lambda d, k: _fmt((d.get(k) or {}).get("macro_f1"))  # noqa: E731
        lines.append(f"| {s['exp_id']} | {cell(bl, 'hi')} | {cell(bl, 'bn')} | {cell(bs, 'bengali')} | "
                     f"{cell(bs, 'devanagari')} | {cell(bs, 'latin')} | {cell(bs, 'mixed')} |")
    for sel in selections:
        lines += ["", f"## Selection: {sel['group']}", "",
                  f"Visit order (cheapest first): {', '.join(sel.get('visit_order') or [])}.", "",
                  f"**Chosen: {sel['chosen']}**", "",
                  "| candidate | vs current | score diff | paired diff [95% CI] | fold wins | beats? | reason |",
                  "|---|---|---:|---|---:|---|---|"]
        for st in sel["steps"]:
            c = sel["comparisons"].get(f"{st['candidate']} vs {st['vs']}", {})
            pd_ = (c.get("paired") or {}).get("selection_proxy") or {}
            fw = c.get("fold_wins") or {}
            lines.append(f"| {st['candidate']} | {st['vs']} | {_fmt(c.get('score_diff'))} | "
                         f"{_fmt(pd_.get('mean'))} [{_fmt((pd_.get('ci95') or [None])[0])}, "
                         f"{_fmt((pd_.get('ci95') or [None, None])[1])}] | "
                         f"{fw.get('wins', 'n/a')}/{fw.get('folds', 'n/a')} | "
                         f"{'yes' if st['beats'] else 'no'} | {st['reason']} |")
    if not rows:
        lines += ["", "No CV run has been aggregated yet (not run yet)."]
    return "\n".join(lines) + "\n"


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
