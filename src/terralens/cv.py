"""Video-grouped cross-validation on the train + val pool, and the statistics used to compare CV runs.

Folds
    The pool is every Source A comment in ``train_ids.txt`` + ``val_ids.txt`` (3,287 comments, 54 videos). The
    test split is never part of it. ``assign_cv_folds`` uses StratifiedGroupKFold (group = video_id, stratify =
    label x lang); ``choose_cv_seed`` tries seeds 42..61 and keeps the first one that passes ``check_folds``.
    The folds are written once to ``data/splits/cv_folds.csv`` (id, video_id, lang, label, fold; no text).

Statistics (all on pooled out-of-fold (OOF) predictions)
    - video bootstrap: videos are resampled with replacement (comments of one video are correlated), 1,000 draws
    - balanced-prior Macro F1: the OOF rows resampled to a 33/33/33 class mix (1,000 draws, fixed seed)
    - selection score = mean(pooled OOF Macro F1, balanced-prior OOF Macro F1), because the hidden class mix is
      unknown
    - ``beats(a, b)``: a beats b only if its selection score is higher by at least ``MIN_GAIN`` (0.01) AND either
      the video-bootstrap 95% CI of the paired difference excludes 0 or the gain holds in at least 4 of 5 folds.
      Otherwise the simpler / cheaper candidate is kept (``select``).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from terralens import LABELS

ROOT = Path(__file__).resolve().parents[2]
CV_FOLDS = ROOT / "data" / "splits" / "cv_folds.csv"
N_FOLDS = 5
SEEDS = range(42, 62)
LANGS = ("hi", "bn")
MIN_AGAINST = 10
MIN_GAIN = 0.01
MIN_FOLD_WINS = 4
N_BOOT = 1000
SELECTION_RULE = (
    "selection score = mean(pooled OOF Macro F1, balanced-prior OOF Macro F1 [33/33/33 resampling, 1,000 draws]). "
    f"A candidate beats another only if its selection score is higher by >= {MIN_GAIN} AND (the video-bootstrap 95% "
    f"CI of the paired difference excludes 0 OR the gain holds in >= {MIN_FOLD_WINS} of {N_FOLDS} folds); otherwise "
    "the simpler / cheaper candidate is kept. Candidates are visited from cheapest to most expensive and the current "
    "choice is replaced only by a candidate that beats it.")


# ============================================================================================ folds


def assign_cv_folds(df: pd.DataFrame, seed: int, n_folds: int = N_FOLDS) -> np.ndarray:
    """Fold number (0..n_folds-1) per row of ``df``; every video lands in exactly one fold."""
    import warnings

    from sklearn.model_selection import StratifiedGroupKFold

    strat = df["label"].astype(str) + "_" + df["lang"].astype(str)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.full(len(df), -1)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        for k, (_, idx) in enumerate(sgkf.split(df, strat, groups=df["video_id"])):
            fold[idx] = k
    return fold


def bengali_against_videos(df: pd.DataFrame) -> int:
    return int(df.loc[(df["lang"] == "bn") & (df["label"] == "Against"), "video_id"].nunique())


def check_folds(df: pd.DataFrame, fold, min_against: int = MIN_AGAINST, n_folds: int = N_FOLDS,
                bengali_rule: bool = True) -> tuple[bool, dict]:
    """(ok, per-fold info). ok = every fold has both languages and >= min_against Against comments, and, when the
    pool has at least ``n_folds`` Bengali videos with an Against comment, every fold has one of them."""
    fold = np.asarray(fold)
    need_bn_against = bengali_rule and bengali_against_videos(df) >= n_folds
    info, ok = {}, True
    for k in range(n_folds):
        part = df[fold == k]
        n_against = int((part["label"] == "Against").sum())
        langs = sorted(part["lang"].unique().tolist())
        bn_vids = bengali_against_videos(part)
        info[k] = {"n": int(len(part)), "videos": int(part["video_id"].nunique()), "against": n_against,
                   "langs": langs, "bn_against_videos": bn_vids}
        if n_against < min_against or not set(LANGS) <= set(langs) or (need_bn_against and bn_vids < 1):
            ok = False
    return ok, info


def choose_cv_seed(df: pd.DataFrame, seeds=SEEDS, min_against: int = MIN_AGAINST, n_folds: int = N_FOLDS,
                   bengali_rule: bool = True) -> tuple[int | None, np.ndarray | None, list]:
    tried = []
    for seed in seeds:
        fold = assign_cv_folds(df, seed, n_folds)
        ok, info = check_folds(df, fold, min_against, n_folds, bengali_rule)
        tried.append({"seed": seed, "ok": ok, "against_per_fold": [info[k]["against"] for k in range(n_folds)],
                      "bn_against_videos_per_fold": [info[k]["bn_against_videos"] for k in range(n_folds)]})
        if ok:
            return seed, fold, tried
    return None, None, tried


def fold_counts(df: pd.DataFrame, fold, n_folds: int = N_FOLDS) -> dict:
    """Counts per fold x label x language (plus videos)."""
    fold = np.asarray(fold)
    out = {}
    for k in range(n_folds):
        part = df[fold == k]
        out[str(k)] = {
            "n": int(len(part)), "videos": int(part["video_id"].nunique()),
            "label": {lab: int((part["label"] == lab).sum()) for lab in LABELS},
            "by_lang": {lang: {lab: int(((part["lang"] == lang) & (part["label"] == lab)).sum()) for lab in LABELS}
                        for lang in LANGS},
            "bn_against_videos": bengali_against_videos(part),
        }
    return out


def read_cv_folds(path: str | Path = CV_FOLDS) -> pd.DataFrame:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/make_cv_folds.py")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["fold"] = df["fold"].astype(int)
    return df


def source_a_frame() -> pd.DataFrame:
    """Source A in the training schema (``splits.normalise_frame``)."""
    from terralens.splits import SOURCE_A, normalise_frame

    return normalise_frame(pd.read_csv(SOURCE_A, dtype=str, keep_default_na=False), "youtube")


def load_cv_pool(cv_path=CV_FOLDS) -> pd.DataFrame:
    """Source A rows of the CV pool with their ``fold``. Fails if any test id is in the fold file."""
    from terralens.splits import read_ids

    folds = read_cv_folds(cv_path)
    test_ids = set(read_ids("test"))
    leak = sorted(set(folds["id"]) & test_ids)
    if leak:
        raise ValueError(f"{cv_path}: {len(leak)} test ids are in the CV pool (e.g. {leak[:3]}); rebuild the folds")
    pool = source_a_frame().merge(folds[["id", "fold"]], on="id", how="inner")
    missing = len(folds) - len(pool)
    if missing:
        print(f"  warning: {missing} ids of {cv_path} are not in Source A (skipped)", flush=True)
    return pool


def write_oof(path: Path, df: pd.DataFrame, fold: int, pred, proba) -> Path:
    """Out-of-fold file: id, video_id, fold, gold, pred, lang, script, prob_<label> (no comment text)."""
    oof = pd.DataFrame({"id": df["id"].values, "video_id": df["video_id"].values, "fold": fold,
                        "gold": df["label"].values, "pred": list(pred), "lang": df["lang"].values,
                        "script": df["script"].values})
    proba = np.asarray(proba, dtype=float)
    for j, lab in enumerate(LABELS):
        oof[f"prob_{lab}"] = np.round(proba[:, j], 6)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    oof.to_csv(path, index=False, encoding="utf-8")
    return path


def one_hot(pred) -> np.ndarray:
    out = np.zeros((len(pred), len(LABELS)))
    for i, lab in enumerate(pred):
        out[i, LABELS.index(lab)] = 1.0
    return out


# ============================================================================================ metrics


def _f1_from_cm(cm: np.ndarray) -> np.ndarray:
    """Per-class F1 from confusion matrices (..., k, k) with gold rows and predicted columns."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    fp = cm.sum(axis=-2) - tp
    fn = cm.sum(axis=-1) - tp
    denom = 2 * tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), 0.0)


def _codes(labels) -> np.ndarray:
    m = {lab: i for i, lab in enumerate(LABELS)}
    return np.array([m.get(str(v), -1) for v in labels])


def confusion(gold, pred, weights=None) -> np.ndarray:
    g, p = _codes(gold), _codes(pred)
    w = np.ones(len(g)) if weights is None else np.asarray(weights, dtype=float)
    cm = np.zeros((len(LABELS), len(LABELS)))
    ok = (g >= 0) & (p >= 0)
    np.add.at(cm, (g[ok], p[ok]), w[ok])
    return cm


def macro_from_cm(cm: np.ndarray) -> float:
    return float(_f1_from_cm(cm).mean())


def reweighted_macro_f1(gold, pred) -> float:
    """Macro F1 of the confusion matrix with every gold class rescaled to the same total (the expected confusion
    under a 33/33/33 class mix). Deterministic; used inside the paired bootstrap instead of a nested resample."""
    cm = confusion(gold, pred)
    tot = cm.sum(axis=1, keepdims=True)
    cm = np.where(tot > 0, cm / np.where(tot > 0, tot, 1), 0.0)
    return macro_from_cm(cm)


def balanced_prior_macro_f1(gold, pred, draws: int = N_BOOT, seed: int = 42) -> dict:
    """Mean (and 2.5 / 97.5 percentiles) of Macro F1 after resampling to a 33/33/33 class mix.

    Each draw takes n/3 rows of every class with replacement (n = number of rows). Classes with no rows are left
    out of the draw (and reported)."""
    g, p = _codes(gold), _codes(pred)
    n = len(g)
    rng = np.random.default_rng(seed)
    per = max(1, n // len(LABELS))
    pools = [np.flatnonzero(g == c) for c in range(len(LABELS))]
    present = [c for c, idx in enumerate(pools) if len(idx)]
    scores = np.empty(draws)
    for b in range(draws):
        idx = np.concatenate([pools[c][rng.integers(0, len(pools[c]), per)] for c in present])
        cm = np.zeros((len(LABELS), len(LABELS)))
        np.add.at(cm, (g[idx], p[idx]), 1)
        scores[b] = macro_from_cm(cm)
    return {"mean": round(float(scores.mean()), 4),
            "p2.5": round(float(np.percentile(scores, 2.5)), 4), "p97.5": round(float(np.percentile(scores, 97.5)), 4),
            "draws": draws, "seed": seed, "rows_per_class": per,
            "classes_missing": [LABELS[c] for c in range(len(LABELS)) if c not in present]}


def selection_score(pooled_macro: float, balanced_macro: float) -> float:
    return round((float(pooled_macro) + float(balanced_macro)) / 2, 4)


def _video_cms(gold, pred, videos) -> tuple[np.ndarray, np.ndarray]:
    """(per-video confusion matrices (V, k, k), video ids)."""
    g, p = _codes(gold), _codes(pred)
    vids, inv = np.unique(np.asarray(videos, dtype=str), return_inverse=True)
    cms = np.zeros((len(vids), len(LABELS), len(LABELS)))
    ok = (g >= 0) & (p >= 0)
    np.add.at(cms, (inv[ok], g[ok], p[ok]), 1)
    return cms, vids


def _against_from_cm(cm):
    return _f1_from_cm(cm)[..., LABELS.index("Against")]


def _acc_from_cm(cm):
    tot = cm.sum(axis=(-2, -1))
    return np.where(tot > 0, np.trace(cm, axis1=-2, axis2=-1) / np.where(tot > 0, tot, 1), 0.0)


def _reweighted_from_cm(cm):
    tot = cm.sum(axis=-1, keepdims=True)
    cmn = np.where(tot > 0, cm / np.where(tot > 0, tot, 1), 0.0)
    return _f1_from_cm(cmn).mean(axis=-1)


def video_bootstrap(gold, pred, videos, draws: int = N_BOOT, seed: int = 42) -> dict:
    """95% CIs for Macro F1, Against F1 and accuracy, resampling VIDEOS with replacement."""
    cms, vids = _video_cms(gold, pred, videos)
    rng = np.random.default_rng(seed)
    m = np.stack([np.bincount(rng.integers(0, len(vids), len(vids)), minlength=len(vids)) for _ in range(draws)])
    boot = np.tensordot(m, cms, axes=(1, 0))  # (draws, k, k)
    out = {"n_videos": int(len(vids)), "draws": draws, "seed": seed, "unit": "video"}
    for name, fn in (("macro_f1", lambda c: _f1_from_cm(c).mean(axis=-1)), ("against_f1", _against_from_cm),
                     ("accuracy", _acc_from_cm)):
        vals = fn(boot)
        out[name] = [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]
    return out


def paired_difference(gold, pred_a, pred_b, videos, draws: int = N_BOOT, seed: int = 42) -> dict:
    """Video-bootstrap distribution of (a - b) for the selection-score proxy, Macro F1 and Against F1.

    The selection-score proxy inside the bootstrap is mean(Macro F1, class-reweighted Macro F1)."""
    ca, vids = _video_cms(gold, pred_a, videos)
    cb, _ = _video_cms(gold, pred_b, videos)
    rng = np.random.default_rng(seed)
    m = np.stack([np.bincount(rng.integers(0, len(vids), len(vids)), minlength=len(vids)) for _ in range(draws)])
    ba, bb = np.tensordot(m, ca, axes=(1, 0)), np.tensordot(m, cb, axes=(1, 0))

    def sel(c):
        return (_f1_from_cm(c).mean(axis=-1) + _reweighted_from_cm(c)) / 2

    out = {"n_videos": int(len(vids)), "draws": draws, "seed": seed}
    for name, fn in (("selection_proxy", sel), ("macro_f1", lambda c: _f1_from_cm(c).mean(axis=-1)),
                     ("against_f1", _against_from_cm)):
        d = fn(ba) - fn(bb)
        lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
        out[name] = {"mean": round(float(d.mean()), 4), "ci95": [round(lo, 4), round(hi, 4)],
                     "excludes_0": bool(lo > 0 or hi < 0), "p_a_better": round(float((d > 0).mean()), 4)}
    return out


def fold_wins(gold, pred_a, pred_b, folds) -> dict:
    """Per-fold selection-score proxy difference (a - b); wins = folds where a is higher."""
    gold, pred_a, pred_b, folds = (np.asarray(x, dtype=object) for x in (gold, pred_a, pred_b, folds))
    diffs = {}
    for k in sorted(set(folds.tolist())):
        m = folds == k
        sa = (macro_from_cm(confusion(gold[m], pred_a[m])) + reweighted_macro_f1(gold[m], pred_a[m])) / 2
        sb = (macro_from_cm(confusion(gold[m], pred_b[m])) + reweighted_macro_f1(gold[m], pred_b[m])) / 2
        diffs[str(k)] = round(sa - sb, 4)
    return {"diff_by_fold": diffs, "wins": int(sum(d > 0 for d in diffs.values())), "folds": len(diffs)}


def required_fold_wins(n_folds: int) -> int:
    """4 of 5 folds; for a partial run the same share, rounded up (3 of 3, 2 of 2)."""
    return MIN_FOLD_WINS if n_folds == N_FOLDS else max(1, math.ceil(MIN_FOLD_WINS / N_FOLDS * n_folds))


def beats(score_a: float, score_b: float, paired: dict, wins: dict, min_gain: float = MIN_GAIN,
          min_fold_wins: int | None = None) -> tuple[bool, str]:
    """The selection rule (see module docstring). Returns (a beats b, reason)."""
    gain = round(float(score_a) - float(score_b), 4)
    if gain < min_gain:
        return False, f"gain {gain:+.4f} < {min_gain}"
    ci = paired["selection_proxy"]
    ci_ok = bool(ci["ci95"][0] > 0)
    need = required_fold_wins(wins["folds"]) if min_fold_wins is None else min_fold_wins
    folds_ok = wins["wins"] >= need
    if ci_ok or folds_ok:
        why = []
        if ci_ok:
            why.append(f"paired CI {ci['ci95']} excludes 0")
        if folds_ok:
            why.append(f"wins {wins['wins']}/{wins['folds']} folds")
        return True, f"gain {gain:+.4f}; " + " and ".join(why)
    return False, (f"gain {gain:+.4f} but paired CI {ci['ci95']} includes 0 and wins only "
                   f"{wins['wins']}/{wins['folds']} folds")


def select(candidates: list[dict], compare) -> dict:
    """Apply the rule. ``candidates``: [{"exp_id", "selection_score", "cost"}]; ``compare(a, b)`` -> (bool, reason)
    says whether a beats b. Visit from cheapest to most expensive (ties: lower score first, then exp_id), keep the
    current choice unless a later candidate beats it."""
    order = sorted(candidates, key=lambda c: (c.get("cost", 0), c["selection_score"], c["exp_id"]))
    if not order:
        return {"chosen": None, "steps": []}
    chosen, steps = order[0], []
    for cand in order[1:]:
        ok, why = compare(cand, chosen)
        steps.append({"candidate": cand["exp_id"], "vs": chosen["exp_id"], "beats": ok, "reason": why})
        if ok:
            chosen = cand
    return {"chosen": chosen["exp_id"], "steps": steps, "visit_order": [c["exp_id"] for c in order]}


# ============================================================================================ ensembles


def average_probs(prob_list, weights=None) -> np.ndarray:
    """Weighted mean of (n, 3) probability arrays (equal weights by default)."""
    arrs = [np.asarray(p, dtype=float) for p in prob_list]
    w = np.ones(len(arrs)) if weights is None else np.asarray(weights, dtype=float)
    if len(w) != len(arrs) or (w < 0).any() or w.sum() <= 0:
        raise ValueError(f"weights {list(w)} do not fit {len(arrs)} members")
    w = w / w.sum()
    return sum(wi * a for wi, a in zip(w, arrs))


def weight_grid(n_members: int, step: float = 0.1) -> list[tuple[float, ...]]:
    """All weight vectors on the simplex with the given step (each weight > 0)."""
    k = int(round(1 / step))
    out = []

    def rec(prefix, left, slots):
        if slots == 1:
            if left > 0:
                out.append(tuple(round(x * step, 4) for x in prefix + [left]))
            return
        for i in range(1, left):
            rec(prefix + [i], left - i, slots - 1)

    rec([], k, n_members)
    return out


def proba_to_labels(proba) -> list[str]:
    return [LABELS[i] for i in np.asarray(proba).argmax(axis=1)]


def nested_cv_weights(gold, probs: list[np.ndarray], folds, step: float = 0.1) -> tuple[np.ndarray, dict]:
    """Ensemble probabilities where the weights for fold k are chosen on the OTHER folds only.

    Weights maximise the selection-score proxy mean(Macro F1, class-reweighted Macro F1) on the other folds' OOF rows.
    Returns (honest OOF probabilities, {fold: weights})."""
    gold = np.asarray(gold, dtype=object)
    folds = np.asarray(folds)
    grid = weight_grid(len(probs), step)
    out = np.zeros_like(np.asarray(probs[0], dtype=float))
    chosen = {}
    for k in sorted(set(folds.tolist())):
        inner = folds != k
        best, best_w = -1.0, None
        for w in grid:
            pred = proba_to_labels(average_probs([p[inner] for p in probs], w))
            s = (macro_from_cm(confusion(gold[inner], pred)) + reweighted_macro_f1(gold[inner], pred)) / 2
            if s > best + 1e-12:
                best, best_w = s, w
        chosen[str(k)] = list(best_w)
        out[folds == k] = average_probs([p[folds == k] for p in probs], best_w)
    return out, chosen
