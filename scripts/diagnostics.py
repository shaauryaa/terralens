"""Dataset, selection and generalisation diagnostics from local files only (CPU, no API, no training).

Reads data/processed/*.csv, data/challenge/challenge.csv, data/splits/*_ids.txt, results/*.json and the per-row
prediction files in results/predictions/. Computes:

    class_balance     class counts overall, per language, split, language x split, script and script x label;
                      videos with at least one Against comment; class mix of every training source (A train, B, C,
                      D and the combined E3/E4 set) against the real-comment mix
    resampling        Macro F1 / Against F1 of every system after resampling test to other mixes (1,000 draws of
                      1,000 comments, fixed seed): 50/50 Hindi/Bengali (each language keeps its own class mix),
                      several None/Favour/Against priors, and both together. All systems share the same draws.
    paired            paired bootstrap of the test (and val) Macro F1 difference between pairs of systems
    selection         val-vs-test gaps, train loss and val curve per epoch, seed spread, effect of val-tuned
                      offsets, val/test rank agreement, number of configurations scored on test
    robustness        noisy test copy and challenge set scores from the saved predictions; test Macro F1 per
                      comment-length bucket
    ensemble_val      majority vote of saved predictions on VALIDATION only (test is not scored)
    timing (--timing) CPU forward-pass time per 1,000 test-like comments for mmBERT-base and a Qwen3-4B-shaped
                      model (random weights, same compute; token lengths from the real test comments), plus T4
                      inference times taken from the result files

Output: results/diagnostics.json (and a short printed summary).

Usage:
    python scripts/diagnostics.py
    python scripts/diagnostics.py --timing          # also time CPU inference (a few extra minutes)
    python scripts/diagnostics.py --limit 20        # dry run: 20 draws, prints, writes nothing
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from terralens import CLAIM, LABELS  # noqa: E402
from terralens.evaluate import against_f1, macro_f1  # noqa: E402
from terralens.reporting import write_result  # noqa: E402
from terralens.splits import read_ids  # noqa: E402

SEED = 42
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
PRED_DIR = RESULTS / "predictions"
LANGS = ("hi", "bn")

# Systems with per-row val and test predictions (E0 is built from the majority label).
SYSTEMS = ["e0_majority", "e1_qwen3_8b_0shot", "e1_qwen3_8b_5shot", "e1_gemma3_12b_0shot", "e1_gemma3_12b_5shot",
           "e2_xlmr", "e2_muril", "e2_indicbertv2", "e2_mmbert", "e3_best_plus_b", "e3_best_plus_bcd", "e4_qlora",
           "e4_qlora_robust"]

# Target mixes for prior-shift resampling, in LABELS order (Favour, Against, None).
PRIOR_MIXES = {
    "observed_test": None,  # filled from the test labels
    "source_a_overall": None,  # filled from all Source A labels
    "uniform_33_33_33": {"Favour": 1 / 3, "Against": 1 / 3, "None": 1 / 3},
    "none50_fav25_ag25": {"Favour": 0.25, "Against": 0.25, "None": 0.50},
    "none50_fav40_ag10": {"Favour": 0.40, "Against": 0.10, "None": 0.50},
    "none40_fav40_ag20": {"Favour": 0.40, "Against": 0.20, "None": 0.40},
}

PAIRS = [("e4_qlora", "e1_qwen3_8b_5shot"), ("e4_qlora", "e1_gemma3_12b_0shot"), ("e4_qlora", "e2_mmbert"),
         ("e4_qlora", "e4_qlora_robust"), ("e2_mmbert", "e3_best_plus_bcd"), ("e2_mmbert", "e3_best_plus_b")]

ENSEMBLES = {
    "e4+qwen8b_5shot+gemma12b_0shot": ["e4_qlora", "e1_qwen3_8b_5shot", "e1_gemma3_12b_0shot"],
    "e4+mmbert+gemma12b_0shot": ["e4_qlora", "e2_mmbert", "e1_gemma3_12b_0shot"],
    "e4+e4_robust+mmbert": ["e4_qlora", "e4_qlora_robust", "e2_mmbert"],
}


# ============================================================================== pure helpers (tested)


def label_counts(labels) -> dict:
    """{"Favour": n, "Against": n, "None": n, "total": n} in LABELS order."""
    labels = list(labels)
    out = {lab: int(sum(1 for y in labels if y == lab)) for lab in LABELS}
    out["total"] = len(labels)
    return out


def class_mix(counts: dict) -> dict:
    """Proportions per label from a label_counts dict (rounded to 4 places)."""
    total = sum(counts.get(lab, 0) for lab in LABELS)
    return {lab: round(counts.get(lab, 0) / total, 4) if total else 0.0 for lab in LABELS}


def grouped_counts(df: pd.DataFrame, by: list[str]) -> dict:
    """label_counts per group; the key joins the group values with '|'."""
    out = {}
    for key, g in df.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        out["|".join(str(k) for k in key)] = label_counts(g["label"])
    return out


def videos_with_label(df: pd.DataFrame, label: str = "Against", by: str = "lang") -> dict:
    """Distinct videos with at least one comment of ``label``, and all distinct videos, per ``by`` value."""
    out = {}
    for key, g in df.groupby(by, sort=True):
        out[str(key)] = {"videos_with_label": int(g.loc[g["label"] == label, "video_id"].nunique()),
                         "videos": int(g["video_id"].nunique())}
    return out


def prior_ratio(mix: dict, reference: dict) -> dict:
    """mix / reference per label (how over-represented each class is relative to the reference)."""
    return {lab: round(mix[lab] / reference[lab], 2) if reference.get(lab) else None for lab in LABELS}


def f1_per_class(y_true_idx: np.ndarray, y_pred_idx: np.ndarray) -> np.ndarray:
    """F1 for each class (integer codes 0..2 in LABELS order); the mean equals terralens.evaluate.macro_f1."""
    return f1_score(y_true_idx, y_pred_idx, labels=list(range(len(LABELS))), average=None, zero_division=0)


def encode(labels) -> np.ndarray:
    idx = {lab: i for i, lab in enumerate(LABELS)}
    return np.array([idx[y] for y in labels], dtype=np.int64)


def stratified_sample(strata, target: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of ``n`` rows drawn with replacement so that stratum s has expected share target[s].

    The number per stratum is multinomial(n, target); rows within a stratum are drawn uniformly. Every stratum in
    ``target`` with a positive weight must occur in ``strata``.
    """
    strata = np.asarray(list(strata), dtype=object)
    keys = [k for k, w in target.items() if w > 0]
    weights = np.array([target[k] for k in keys], dtype=float)
    weights = weights / weights.sum()
    counts = rng.multinomial(n, weights)
    out = []
    for k, c in zip(keys, counts):
        pool = np.flatnonzero(strata == k)
        if len(pool) == 0:
            raise ValueError(f"stratum {k!r} has no rows")
        out.append(pool[rng.integers(0, len(pool), c)])
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


def resampled_scores(y_true, preds: dict, strata, target: dict, n: int, draws: int, seed: int) -> dict:
    """Macro F1 and Against F1 of every system over ``draws`` stratified resamples (the same draws for all).

    Returns {system: {"macro_f1": {mean, sd, lo, hi}, "against_f1": {...}}}, lo/hi = 2.5 / 97.5 percentiles.
    """
    rng = np.random.default_rng(seed)
    yt = encode(y_true)
    yp = {name: encode(p) for name, p in preds.items()}
    a = LABELS.index("Against")
    macro = {name: np.empty(draws) for name in preds}
    ag = {name: np.empty(draws) for name in preds}
    for b in range(draws):
        idx = stratified_sample(strata, target, n, rng)
        for name, p in yp.items():
            f = f1_per_class(yt[idx], p[idx])
            macro[name][b], ag[name][b] = f.mean(), f[a]
    return {name: {"macro_f1": _summ(macro[name]), "against_f1": _summ(ag[name])} for name in preds}


def paired_bootstrap_diff(y_true, pred_a, pred_b, draws: int = 1000, seed: int = SEED) -> dict:
    """Paired bootstrap (uniform resampling of comments) of Macro F1(a) - Macro F1(b)."""
    rng = np.random.default_rng(seed)
    yt, pa, pb = encode(y_true), encode(pred_a), encode(pred_b)
    n = len(yt)
    d = np.empty(draws)
    for b in range(draws):
        s = rng.integers(0, n, n)
        d[b] = f1_per_class(yt[s], pa[s]).mean() - f1_per_class(yt[s], pb[s]).mean()
    return {"observed": round(macro_f1(y_true, pred_a) - macro_f1(y_true, pred_b), 4),
            "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
            "p_a_better": round(float((d > 0).mean()), 3), "draws": draws, "seed": seed}


def majority_vote(pred_lists: list, tie_break: int = 0) -> list[str]:
    """Row-wise majority label; if no label has a strict majority, use the prediction of system ``tie_break``."""
    out = []
    for row in zip(*pred_lists):
        vals, counts = np.unique(np.asarray(row, dtype=object), return_counts=True)
        top = counts.max()
        winners = [v for v, c in zip(vals, counts) if c == top]
        out.append(winners[0] if len(winners) == 1 else row[tie_break])
    return out


def history_summary(res: dict) -> dict:
    """Train loss and val Macro F1 at the best and the last epoch, val-test gap, effect of val-tuned offsets."""
    h = res.get("history") or []
    best = res.get("best_epoch")
    hb = next((e for e in h if e["epoch"] == best), None)
    out = {"epochs_run": len(h), "best_epoch": best,
           "train_loss_by_epoch": [e["train_loss"] for e in h], "val_macro_f1_by_epoch": [e["val_macro_f1"] for e in h],
           "train_loss_at_best": hb["train_loss"] if hb else None,
           "train_loss_last": h[-1]["train_loss"] if h else None,
           "val_macro_f1": res["val"]["macro_f1"], "test_macro_f1": res["test"]["macro_f1"],
           "val_minus_test": round(res["val"]["macro_f1"] - res["test"]["macro_f1"], 4),
           "val_against_f1": res["val"]["against_f1"], "test_against_f1": res["test"]["against_f1"],
           "val_ci95": res["val"].get("ci95", {}).get("macro_f1"), "test_ci95": res["test"].get("ci95", {}).get("macro_f1")}
    th = res.get("thresholds")
    if th:
        out["offsets"] = th["offsets"]
        out["val_gain_from_offsets"] = round(th["val_tuned"]["macro_f1"] - res["val"]["macro_f1"], 4)
        out["test_change_from_offsets"] = round(th["test_tuned"]["macro_f1"] - res["test"]["macro_f1"], 4)
    return out


def length_bucket(text: str) -> str:
    n = len(str(text).split())
    return "1-10" if n <= 10 else "11-30" if n <= 30 else "31+"


def _summ(x: np.ndarray) -> dict:
    return {"mean": round(float(x.mean()), 4), "sd": round(float(x.std(ddof=1)) if len(x) > 1 else 0.0, 4),
            "lo": round(float(np.percentile(x, 2.5)), 4), "hi": round(float(np.percentile(x, 97.5)), 4)}


# ============================================================================== loading


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_result(exp_id: str) -> dict | None:
    p = RESULTS / f"{exp_id}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_predictions(split: str) -> tuple[pd.DataFrame, dict]:
    """(frame with id, gold, lang, script; {system: predictions aligned with the frame})."""
    base = read_csv(PRED_DIR / f"e4_qlora_{split}.csv")[["id", "gold", "lang", "script"]]
    preds = {}
    for name in SYSTEMS:
        if name == "e0_majority":
            continue
        p = PRED_DIR / f"{name}_{split}.csv"
        if not p.exists():
            continue
        d = read_csv(p).set_index("id")
        if set(d.index) != set(base["id"]) or (d.loc[base["id"], "gold"].values != base["gold"].values).any():
            raise ValueError(f"{p.name}: ids or gold labels differ from e4_qlora_{split}.csv")
        preds[name] = d.loc[base["id"], "pred"].tolist()
    e0 = load_result("e0_majority")
    preds = {"e0_majority": [e0["config"]["label"]] * len(base), **preds}
    return base, preds


# ============================================================================== sections


def section_class_balance() -> dict:
    a = read_csv(PROCESSED / "source_a.csv")
    split_of = {}
    for name in ("train", "val", "test"):
        split_of.update({i: name for i in read_ids(name)})
    a["split"] = a["id"].map(split_of).fillna("unsplit")
    real_mix = class_mix(label_counts(a["label"]))
    out = {"source_a": {
        "overall": label_counts(a["label"]),
        "overall_mix": real_mix,
        "by_lang": grouped_counts(a, ["lang"]),
        "by_split": grouped_counts(a, ["split"]),
        "by_lang_split": grouped_counts(a, ["lang", "split"]),
        "by_script": grouped_counts(a, ["script"]),
        "by_lang_script": grouped_counts(a, ["lang", "script"]),
        "videos_with_against_by_lang": videos_with_label(a, "Against", "lang"),
        "videos_with_against_by_split": videos_with_label(a, "Against", "split"),
        "videos_with_against_by_lang_split": videos_with_label(a.assign(ls=a["lang"] + "|" + a["split"]), "Against", "ls"),
    }}
    srcs = {"A_train": a[a["split"] == "train"]}
    for key, fname in (("B_translated", "translated.csv"), ("C_romanised", "romanised.csv"), ("D_synthetic", "synthetic.csv")):
        p = PROCESSED / fname
        if p.exists():
            srcs[key] = read_csv(p)
    srcs["E3_E4_combined"] = pd.concat([s[["label"]] for s in srcs.values()], ignore_index=True)
    out["training_sources"] = {}
    for key, df in srcs.items():
        c = label_counts(df["label"])
        mix = class_mix(c)
        out["training_sources"][key] = {"counts": c, "mix": mix, "ratio_to_source_a_mix": prior_ratio(mix, real_mix)}
    b = srcs.get("B_translated")
    if b is not None and "source_dataset" in b:
        out["training_sources"]["B_by_dataset"] = grouped_counts(b, ["source_dataset"])
    c = srcs.get("C_romanised")
    if c is not None and "src_source" in c:
        out["training_sources"]["C_by_origin"] = grouped_counts(c, ["src_source"])
    ch = ROOT / "data" / "challenge" / "challenge.csv"
    if ch.exists():
        out["challenge_set"] = label_counts(read_csv(ch)["label"])
    return out


def section_resampling(draws: int, n: int) -> dict:
    test, preds = load_predictions("test")
    y = test["gold"].tolist()
    a = read_csv(PROCESSED / "source_a.csv")
    lab_mix_test = class_mix(label_counts(y))
    mixes = dict(PRIOR_MIXES)
    mixes["observed_test"] = lab_mix_test
    mixes["source_a_overall"] = class_mix(label_counts(a["label"]))
    out = {"config": {"draws": draws, "sample_size": n, "seed": SEED, "systems": list(preds),
                      "note": "rows are drawn with replacement from the 538 test comments (21 Against, 4 of them "
                              "Bengali), so mixes far from the test mix reuse the same few Against comments many "
                              "times; the intervals show resampling spread, not the uncertainty of a new data set"},
           "plain_test": {k: {"macro_f1": round(macro_f1(y, p), 4), "against_f1": round(against_f1(y, p), 4),
                              "recall": {lab: round(float(np.mean([pp == lab for yy, pp in zip(y, p) if yy == lab])), 4)
                                         for lab in LABELS},
                              "predicted_counts": label_counts(p)}
                          for k, p in preds.items()},
           "language_50_50": None, "prior_mixes": {}, "language_50_50_and_prior": {}}
    # Hindi/Bengali 50/50; each language keeps its own test class mix.
    out["language_50_50"] = resampled_scores(y, preds, test["lang"].tolist(), {"hi": 0.5, "bn": 0.5}, n, draws, SEED)
    for name, mix in mixes.items():
        out["prior_mixes"][name] = {"target_mix": {k: round(v, 4) for k, v in mix.items()},
                                    "scores": resampled_scores(y, preds, y, mix, n, draws, SEED)}
    strata = (test["lang"] + "|" + test["gold"]).tolist()
    for name in ("observed_test", "uniform_33_33_33", "none50_fav25_ag25"):
        mix = mixes[name]
        target = {f"{lg}|{lab}": 0.5 * mix[lab] for lg in LANGS for lab in LABELS}
        out["language_50_50_and_prior"][name] = {"target_mix": {k: round(v, 4) for k, v in mix.items()},
                                                 "scores": resampled_scores(y, preds, strata, target, n, draws, SEED)}
    return out


def section_paired(draws: int) -> dict:
    out = {}
    for split in ("val", "test"):
        df, preds = load_predictions(split)
        y = df["gold"].tolist()
        out[split] = {f"{a} - {b}": paired_bootstrap_diff(y, preds[a], preds[b], draws, SEED)
                      for a, b in PAIRS if a in preds and b in preds}
    return out


def section_selection() -> dict:
    runs = {}
    for p in sorted(RESULTS.glob("e*.json")):
        res = json.loads(p.read_text(encoding="utf-8"))
        if res.get("kind") in ("encoder", "qlora", "llm_prompt", "majority") and "test" in res:
            runs[p.stem] = res
    out = {"configurations_scored_on_test": len(runs), "runs": {}}
    for k, res in runs.items():
        out["runs"][k] = history_summary(res) if res.get("history") else {
            "val_macro_f1": res["val"]["macro_f1"], "test_macro_f1": res["test"]["macro_f1"],
            "val_minus_test": round(res["val"]["macro_f1"] - res["test"]["macro_f1"], 4),
            "val_ci95": res["val"].get("ci95", {}).get("macro_f1"), "test_ci95": res["test"].get("ci95", {}).get("macro_f1")}
    seed_groups = {"e2_mmbert": ["e2_mmbert", "e2_mmbert_s43", "e2_mmbert_s44"],
                   "e3_best_plus_bcd": ["e3_best_plus_bcd", "e3_best_plus_bcd_s43", "e3_best_plus_bcd_s44"],
                   "e4_qlora (same config, rerun)": ["e4_qlora", "e4_qlora_robust"]}
    out["seed_spread"] = {}
    for name, ids in seed_groups.items():
        rs = [runs[i] for i in ids if i in runs]
        out["seed_spread"][name] = {
            "runs": [i for i in ids if i in runs],
            "val_macro_f1": [r["val"]["macro_f1"] for r in rs], "test_macro_f1": [r["test"]["macro_f1"] for r in rs],
            "test_against_f1": [r["test"]["against_f1"] for r in rs],
            "val_range": round(max(r["val"]["macro_f1"] for r in rs) - min(r["val"]["macro_f1"] for r in rs), 4),
            "test_range": round(max(r["test"]["macro_f1"] for r in rs) - min(r["test"]["macro_f1"] for r in rs), 4),
            "best_epochs": [r.get("best_epoch") for r in rs]} if rs else None
    main = [s for s in SYSTEMS if s in runs and s != "e4_qlora_robust"]
    v = pd.Series({s: runs[s]["val"]["macro_f1"] for s in main})
    t = pd.Series({s: runs[s]["test"]["macro_f1"] for s in main})
    out["val_test_rank_agreement"] = {
        "systems": main, "spearman": round(float(v.rank().corr(t.rank())), 3),
        "spearman_without_e0": round(float(v.drop("e0_majority").rank().corr(t.drop("e0_majority").rank())), 3),
        "best_on_val": v.idxmax(), "best_on_test": t.idxmax(),
        "val_rank": {s: int(r) for s, r in v.rank(ascending=False, method="min").items()},
        "test_rank": {s: int(r) for s, r in t.rank(ascending=False, method="min").items()}}
    tuned = {k: r["test_change_from_offsets"] for k, r in out["runs"].items() if "test_change_from_offsets" in r}
    out["offsets_effect"] = {"test_change_by_run": tuned, "runs": len(tuned),
                             "runs_worse_on_test": sum(1 for x in tuned.values() if x < 0),
                             "mean_test_change": round(float(np.mean(list(tuned.values()))), 4) if tuned else None}
    return out


def section_robustness() -> dict:
    out = {"from_predictions": {}}
    for f in sorted(PRED_DIR.glob("*_challenge.csv")) + sorted(PRED_DIR.glob("*_test_noisy.csv")):
        d = read_csv(f)
        out["from_predictions"][f.stem] = {"n": len(d), "macro_f1": round(macro_f1(d["gold"], d["pred"]), 4),
                                           "against_f1": round(against_f1(d["gold"], d["pred"]), 4)}
    test, preds = load_predictions("test")
    a = read_csv(PROCESSED / "source_a.csv").set_index("id")
    buckets = test["id"].map(lambda i: length_bucket(a.loc[i, "text"])).tolist()
    y = test["gold"].tolist()
    by_len = {}
    for bkt in ("1-10", "11-30", "31+"):
        idx = [i for i, b in enumerate(buckets) if b == bkt]
        yy = [y[i] for i in idx]
        by_len[bkt] = {"n": len(idx), "counts": label_counts(yy),
                       "macro_f1": {k: round(macro_f1(yy, [p[i] for i in idx]), 4) for k, p in preds.items()}}
    out["test_by_length_tokens"] = by_len
    return out


def section_ensemble_val() -> dict:
    df, preds = load_predictions("val")
    y = df["gold"].tolist()
    out = {"note": "validation only; test was deliberately not scored", "single": {}, "majority_vote": {}}
    for k in ("e4_qlora", "e1_qwen3_8b_5shot", "e1_gemma3_12b_0shot", "e2_mmbert", "e4_qlora_robust"):
        out["single"][k] = {"macro_f1": round(macro_f1(y, preds[k]), 4), "against_f1": round(against_f1(y, preds[k]), 4)}
    for name, members in ENSEMBLES.items():
        if all(m in preds for m in members):
            p = majority_vote([preds[m] for m in members], tie_break=0)
            out["majority_vote"][name] = {"members": members, "macro_f1": round(macro_f1(y, p), 4),
                                          "against_f1": round(against_f1(y, p), 4)}
    return out


def section_gpu_times() -> dict:
    """Inference seconds per 1,000 comments on the Kaggle T4, from the result files."""
    out = {}
    for k in ("e1_qwen3_8b_0shot", "e1_qwen3_8b_5shot", "e1_gemma3_12b_0shot", "e1_gemma3_12b_5shot"):
        r = load_result(k)
        if r:
            out[k] = {"seconds_per_1000": round(1000 * r["test"]["seconds"] / r["test"]["n"], 1),
                      "basis": f"test generation time {r['test']['seconds']} s for {r['test']['n']} comments"}
    for k in ("e2_mmbert", "e3_best_plus_bcd", "e4_qlora", "e4_qlora_robust"):
        r = load_result(k)
        if r and r.get("history"):
            e = r["history"][0]
            out[k] = {"seconds_per_1000": round(1000 * e["eval_seconds"] / r["val"]["n"], 1),
                      "basis": f"val prediction time {e['eval_seconds']} s for {r['val']['n']} comments (epoch 1)",
                      "train_seconds_per_epoch": r.get("seconds_per_epoch_mean")}
    return out


def section_timing(n_mmbert: int = 128, n_qwen: int = 32) -> dict:
    """CPU forward-pass time with random weights (same compute as trained weights), extrapolated to 1,000."""
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, Qwen3Config

    from terralens.models.encoder import PROMPT_TEMPLATE

    test = read_csv(PROCESSED / "source_a.csv").set_index("id").loc[read_ids("test")]
    texts = test["text"].tolist()
    default_threads = torch.get_num_threads()
    out = {"note": "random weights, fp32, batch 32 (mmBERT) / 8 (Qwen), dynamic padding, real test comments; "
                   "laptop CPU, so a 2-vCPU host is approximated with torch.set_num_threads(2)",
           "cpu_count": __import__("os").cpu_count()}

    def run(model, enc_list):
        t0 = time.time()
        with torch.no_grad():
            for enc in enc_list:
                model(**enc)
        return time.time() - t0

    try:  # mmBERT-base (config and tokenizer are in the local cache)
        cfg = AutoConfig.from_pretrained("jhu-clsp/mmBERT-base", num_labels=3, local_files_only=True)
        tok = AutoTokenizer.from_pretrained("jhu-clsp/mmBERT-base", local_files_only=True)
        torch.manual_seed(SEED)
        model = AutoModelForSequenceClassification.from_config(cfg).eval()
        sub = texts[:n_mmbert]
        encs = [tok([CLAIM] * len(sub[i:i + 32]), sub[i:i + 32], return_tensors="pt", padding=True,
                    truncation="only_second", max_length=128) for i in range(0, len(sub), 32)]
        res = {"params_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 1), "comments_timed": len(sub)}
        for threads in (default_threads, 2):
            torch.set_num_threads(threads)
            run(model, encs[:1])  # warm-up
            s = run(model, encs)
            res[f"threads_{threads}_seconds_per_1000"] = round(1000 * s / len(sub), 1)
        out["mmbert_base"] = res
        del model
    except Exception as exc:  # noqa: BLE001
        out["mmbert_base"] = {"skipped": repr(exc)}

    try:  # Qwen3-4B shape: hidden 2560, 36 layers, 32 heads / 8 KV heads, MLP 9728, vocab 151,936
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", local_files_only=True)  # same tokenizer as Qwen3-4B
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        sub = [PROMPT_TEMPLATE.format(claim=CLAIM, text=t) for t in texts[:n_qwen]]
        encs = [tok(sub[i:i + 8], return_tensors="pt", padding=True, truncation=True, max_length=160)
                for i in range(0, len(sub), 8)]
        res = {"comments_timed": len(sub), "layers_full_model": 36}
        times = {}
        for threads in (default_threads, 2):
            torch.set_num_threads(threads)
            for layers in (2, 4):
                qc = Qwen3Config(vocab_size=151936, hidden_size=2560, intermediate_size=9728, num_hidden_layers=layers,
                                 num_attention_heads=32, num_key_value_heads=8, head_dim=128, tie_word_embeddings=True,
                                 num_labels=3, pad_token_id=tok.pad_token_id)
                torch.manual_seed(SEED)
                model = AutoModelForSequenceClassification.from_config(qc).eval()
                run(model, encs[:1])
                times[(threads, layers)] = run(model, encs)
                del model
            per_layer = (times[(threads, 4)] - times[(threads, 2)]) / 2
            base = times[(threads, 2)] - 2 * per_layer
            full = base + 36 * per_layer
            res[f"threads_{threads}_seconds_per_1000_estimated"] = round(1000 * full / len(sub), 1)
        res["memory_note"] = "4.0B parameters: about 16 GB in fp32, 8 GB in bf16/fp16, 2.5-3 GB in 4-bit (CUDA only)"
        out["qwen3_4b_shape"] = res
        torch.set_num_threads(default_threads)
    except Exception as exc:  # noqa: BLE001
        out["qwen3_4b_shape"] = {"skipped": repr(exc)}
    return out


# ============================================================================== main


def summary_lines(p: dict) -> list[str]:
    cb = p["class_balance"]["source_a"]
    lines = [f"Source A: {cb['overall']} mix {cb['overall_mix']}"]
    for k, v in p["class_balance"]["training_sources"].items():
        if "mix" in v:
            lines.append(f"  {k:16s} n={v['counts']['total']:>6}  mix {v['mix']}")
    lines.append(f"Videos with an Against comment: {cb['videos_with_against_by_lang']}")
    r = p["resampling"]
    lines.append("Test Macro F1 (plain) | 50/50 lang | uniform prior | 50/25/25 prior | 50/50 lang + uniform:")
    for k in r["plain_test"]:
        lines.append(f"  {k:22s} {r['plain_test'][k]['macro_f1']:.3f} | {r['language_50_50'][k]['macro_f1']['mean']:.3f} | "
                     f"{r['prior_mixes']['uniform_33_33_33']['scores'][k]['macro_f1']['mean']:.3f} | "
                     f"{r['prior_mixes']['none50_fav25_ag25']['scores'][k]['macro_f1']['mean']:.3f} | "
                     f"{r['language_50_50_and_prior']['uniform_33_33_33']['scores'][k]['macro_f1']['mean']:.3f}")
    for k, v in p["paired"]["test"].items():
        lines.append(f"  test diff {k}: {v['observed']:+.3f} CI {v['ci95']} P(a>b)={v['p_a_better']}")
    s = p["selection"]
    lines.append(f"Val/test Spearman (without E0): {s['val_test_rank_agreement']['spearman_without_e0']}; "
                 f"offsets worse on test in {s['offsets_effect']['runs_worse_on_test']}/{s['offsets_effect']['runs']} runs")
    if p.get("timing"):
        lines.append(f"CPU timing: {json.dumps(p['timing'])[:400]}")
    return lines


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draws", type=int, default=1000, help="bootstrap draws (default 1000)")
    ap.add_argument("--sample-size", type=int, default=1000, help="comments per resample (hidden set size)")
    ap.add_argument("--timing", action="store_true", help="also time CPU inference with random weights")
    ap.add_argument("--limit", type=int, default=None, help="dry run: use N draws, print, write nothing")
    ap.add_argument("--out", type=Path, default=RESULTS / "diagnostics.json")
    args = ap.parse_args(argv)
    draws = args.limit or args.draws
    t0 = time.time()
    payload = {"kind": "diagnostics", "seed": SEED,
               "config": {"draws": draws, "sample_size": args.sample_size, "timing": args.timing},
               "class_balance": section_class_balance()}
    print(f"class balance done ({time.time() - t0:.0f}s)", flush=True)
    payload["resampling"] = section_resampling(draws, args.sample_size)
    print(f"resampling done ({time.time() - t0:.0f}s)", flush=True)
    payload["paired"] = section_paired(draws)
    payload["selection"] = section_selection()
    payload["robustness"] = section_robustness()
    payload["ensemble_val"] = section_ensemble_val()
    payload["gpu_inference_from_results"] = section_gpu_times()
    if args.timing:
        payload["timing"] = section_timing()
        print(f"timing done ({time.time() - t0:.0f}s)", flush=True)
    print("\n".join(summary_lines(payload)))
    if args.limit:
        print("Dry run: nothing written.")
        return
    path = write_result(args.out.stem, payload, args.out.parent)
    print(f"wrote {path.relative_to(ROOT)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
