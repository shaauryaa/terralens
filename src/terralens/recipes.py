"""Training data for one run: Source A training rows plus extra (training-only) data chosen by a recipe.

Every option is a config key, so each data recipe is a YAML file and never a code fork:

    extra_train          list of CSVs with training-only rows (translated B, romanised C, synthetic D)
    extra_exclude        drop extra rows by origin: "<source_dataset>" or "<source_dataset>:<Label>"
                         (e.g. "kaggle_climate_sentiment:Against" = the Kaggle "Anti" tweets)
    extra_only_labels    keep only extra rows with these labels (e.g. [Against])
    extra_caps           {label: max rows}; labels not listed are not capped
    extra_priority       tiers of source_dataset used when a cap applies: a list whose items are a dataset name or a
                         list of names (one tier). Earlier tiers are taken first, unlisted datasets last; rows are in
                         random order inside a tier (seed = run seed). Without it the sample is random.
    extra_max_rows       total cap on extra rows after the steps above; a stratified sample (label x source_dataset,
                         proportional, seed = run seed). Set by the GPU plan when a QLoRA run would be too long.
    extra_weight         per-row loss weight for every non-YouTube row (YouTube rows weigh 1.0)
    class_weights_from   "all" (default: every training row) or "youtube" (Source A training rows only)
    two_stage_epochs     > 0: first train that many epochs on the extra rows only, then fine-tune on Source A only
    label_corrections    CSV (id, old, new, reviewer) from scripts/apply_label_review.py: human label corrections
                         applied to Source A TRAINING rows and their romanised copies only. Ids in the test split are
                         never changed, and held-out (validation / test) rows are never touched.

``source_dataset`` (the origin of each extra row) comes from the file: translated.csv has it; a romanised row
inherits it from the row it was romanised from (``src_id``): a translated row's dataset, or "youtube_romanised" for
a copy of a Source A comment; synthetic rows are "synthetic".

Leakage guards, applied before the recipe, for every run:
    1. romanised copies of Source A comments are kept only when their ``src_id`` is a training comment of the
       current split (e.g. the training folds in CV), so no copy of a validation / test comment is trained on;
    2. extra rows whose id or cleaned text equals a held-out comment are dropped;
    3. extra rows that near-duplicate a held-out comment (``terralens.dedup``, cosine > 0.9) are dropped.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from terralens import LABELS
from terralens.splits import COLUMNS, normalise_frame

ROOT = Path(__file__).resolve().parents[2]
TRANSLATED = ROOT / "data" / "processed" / "translated.csv"
META = ["src_id", "src_source", "source_dataset", "file"]
RECIPE_KEYS = ("extra_train", "extra_exclude", "extra_only_labels", "extra_caps", "extra_priority", "extra_max_rows", "extra_weight",
               "class_weights_from", "two_stage_epochs", "recipe", "distill_from", "distill_alpha",
               "label_corrections")
YOUTUBE = "youtube"


def _resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _translated_lookup(path: Path = TRANSLATED) -> dict[str, str]:
    if not Path(path).exists():
        return {}
    t = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=lambda c: c in ("id", "source_dataset"))
    return dict(zip(t["id"], t.get("source_dataset", pd.Series([""] * len(t)))))


def load_extra(paths, translated_path: Path = TRANSLATED) -> pd.DataFrame:
    """Extra rows in the common schema plus ``src_id``, ``src_source``, ``source_dataset`` and ``file``."""
    frames = []
    lookup = None
    for path in paths or []:
        raw = pd.read_csv(_resolve(path), dtype=str, keep_default_na=False)
        for col in ("src_id", "src_source", "source_dataset"):
            if col not in raw.columns:
                raw[col] = ""
        stem = Path(path).stem
        if (raw["src_source"] == "translated").any() and (raw["source_dataset"] == "").any():
            lookup = _translated_lookup(translated_path) if lookup is None else lookup
            m = (raw["src_source"] == "translated") & (raw["source_dataset"] == "")
            raw.loc[m, "source_dataset"] = raw.loc[m, "src_id"].map(lookup).fillna("").replace("", "translated_unknown")
        m = (raw["src_source"] == YOUTUBE) & (raw["source_dataset"] == "")
        raw.loc[m, "source_dataset"] = "youtube_romanised"
        m = raw["source_dataset"] == ""
        raw.loc[m, "source_dataset"] = raw.loc[m, "source"].replace("", stem) if "source" in raw else stem
        meta = raw[["id", "src_id", "src_source", "source_dataset"]].drop_duplicates("id").set_index("id")
        norm = normalise_frame(raw)
        norm = norm.join(meta, on="id")
        norm["file"] = Path(path).as_posix()
        frames.append(norm)
    if not frames:
        return pd.DataFrame(columns=COLUMNS + META)
    return pd.concat(frames, ignore_index=True)


def filter_source_a_copies(extra: pd.DataFrame, allowed_ids) -> tuple[pd.DataFrame, int]:
    """Keep romanised copies of Source A comments only when ``src_id`` is in ``allowed_ids`` (training comments of
    the current split). Returns (kept rows, number dropped)."""
    if extra.empty:
        return extra, 0
    allowed = set(map(str, allowed_ids))
    copy = extra["src_source"].fillna("") == YOUTUBE
    bad = copy & ~extra["src_id"].astype(str).isin(allowed)
    return extra[~bad].reset_index(drop=True), int(bad.sum())


def drop_held_out(extra: pd.DataFrame, held: dict[str, pd.DataFrame],
                  near_dup: bool = True) -> tuple[pd.DataFrame, dict]:
    """Drop extra rows whose id / cleaned text equals a held-out row, or that near-duplicate one."""
    report = {"exact": 0, "near_dup": 0}
    if extra.empty or not held:
        return extra, report
    ids = set().union(*[set(df["id"]) for df in held.values()])
    texts = set().union(*[set(df["text"]) for df in held.values()])
    exact = extra["id"].isin(ids) | extra["text"].isin(texts)
    report["exact"] = int(exact.sum())
    extra = extra[~exact].reset_index(drop=True)
    if near_dup and len(extra):
        from terralens.dedup import find_matches

        match = find_matches(extra["text"].tolist(), {k: v["text"].tolist() for k, v in held.items()})
        hit = np.array([m is not None for m in match])
        report["near_dup"] = int(hit.sum())
        extra = extra[~hit].reset_index(drop=True)
    return extra, report


def _excluded(extra: pd.DataFrame, rules) -> pd.Series:
    out = pd.Series(False, index=extra.index)
    for rule in rules or []:
        ds, _, lab = str(rule).partition(":")
        m = extra["source_dataset"] == ds
        if lab:
            if lab not in LABELS:
                raise ValueError(f"extra_exclude {rule!r}: {lab!r} is not one of {LABELS}")
            m &= extra["label"] == lab
        out |= m
    return out


def apply_recipe(extra: pd.DataFrame, cfg: dict, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    """Exclusions, label filter and per-class caps (see module docstring). Returns (rows kept, report)."""
    report = {"rows_in": int(len(extra))}
    if extra.empty:
        report["rows_out"] = 0
        return extra, report
    excl = _excluded(extra, cfg.get("extra_exclude"))
    report["excluded"] = int(excl.sum())
    extra = extra[~excl]
    only = cfg.get("extra_only_labels")
    if only:
        bad = sorted(set(only) - set(LABELS))
        if bad:
            raise ValueError(f"extra_only_labels has unknown labels {bad}")
        before = len(extra)
        extra = extra[extra["label"].isin(only)]
        report["dropped_by_label_filter"] = int(before - len(extra))
    caps = cfg.get("extra_caps") or {}
    bad = sorted(set(caps) - set(LABELS))
    if bad:
        raise ValueError(f"extra_caps has unknown labels {bad}")
    if caps:
        rng = np.random.default_rng(seed)
        prio = {ds: i for i, tier in enumerate(cfg.get("extra_priority") or [])
                for ds in ([tier] if isinstance(tier, str) else tier)}
        parts = []
        for lab in LABELS:
            part = extra[extra["label"] == lab]
            if lab in caps and len(part) > int(caps[lab]):
                order = pd.DataFrame({"rank": part["source_dataset"].map(prio).fillna(len(prio)).to_numpy(),
                                      "r": rng.random(len(part))}, index=part.index)
                keep = order.sort_values(["rank", "r"]).index[: int(caps[lab])]
                part = part.loc[sorted(keep)]
            parts.append(part)
        extra = pd.concat(parts).sort_index()
    cap = cfg.get("extra_max_rows")
    if cap is not None and len(extra) > int(cap):
        report["extra_max_rows"] = int(cap)
        report["rows_before_max_rows"] = int(len(extra))
        extra = stratified_sample(extra, int(cap), ["label", "source_dataset"], seed)
    extra = extra.reset_index(drop=True)
    report["rows_out"] = int(len(extra))
    report["label"] = {lab: int((extra["label"] == lab).sum()) for lab in LABELS}
    report["by_source_dataset"] = {str(k): int(v) for k, v in extra["source_dataset"].value_counts().items()}
    return extra, report


def stratified_sample(df: pd.DataFrame, n: int, by: list[str], seed: int = 42) -> pd.DataFrame:
    """Exactly ``n`` rows, each group of ``by`` kept in proportion to its size (largest remainder), seeded."""
    if n >= len(df):
        return df
    rng = np.random.default_rng(seed)
    sizes = df.groupby(by, sort=True).size()
    quota = sizes / sizes.sum() * n
    take = np.floor(quota).astype(int)
    rest = n - int(take.sum())
    if rest > 0:
        order = (quota - take).sort_values(ascending=False, kind="stable").index[:rest]
        take.loc[order] += 1
    parts = []
    for key, g in df.groupby(by, sort=True):
        k = int(take.loc[key])
        if k:
            parts.append(g.loc[rng.choice(g.index.to_numpy(), size=k, replace=False)])
    return pd.concat(parts).sort_index()


def sample_weights(df: pd.DataFrame, extra_weight: float | None) -> np.ndarray:
    """1.0 for YouTube (Source A) rows, ``extra_weight`` (default 1.0) for every other row."""
    w = 1.0 if extra_weight is None else float(extra_weight)
    return np.where(df["source"].astype(str) == YOUTUBE, 1.0, w).astype(np.float32)


def class_weight_labels(train: pd.DataFrame, cfg: dict) -> list[str]:
    src = cfg.get("class_weights_from", "all") or "all"
    if src not in ("all", YOUTUBE):
        raise ValueError(f"class_weights_from must be 'all' or 'youtube', got {src!r}")
    rows = train[train["source"].astype(str) == YOUTUBE] if src == YOUTUBE else train
    return rows["label"].tolist()


def mix(df: pd.DataFrame) -> dict:
    n = len(df)
    return {lab: round(float((df["label"] == lab).sum()) / n, 4) if n else 0.0 for lab in LABELS}


def guard_extra(extra: pd.DataFrame, a_train: pd.DataFrame, held: dict[str, pd.DataFrame],
                near_dup: bool = True) -> tuple[pd.DataFrame, dict]:
    """The leakage guards (module docstring, 1-3) for one split. Returns (rows kept, report)."""
    report = {"extra_loaded": int(len(extra))}
    extra, n_copy = filter_source_a_copies(extra, a_train["id"])
    report["dropped_romanised_copies_of_held_out"] = n_copy
    extra, rep_h = drop_held_out(extra, held, near_dup)
    report["dropped_matching_held_out"] = rep_h
    return extra, report


def load_label_corrections(path) -> pd.DataFrame:
    """id, old, new (and reviewer) from scripts/apply_label_review.py; labels checked."""
    df = pd.read_csv(_resolve(path), dtype=str, keep_default_na=False)
    missing = {"id", "old", "new"} - set(df.columns)
    if missing:
        raise ValueError(f"label_corrections file lacks columns {sorted(missing)}")
    bad = df[~df["old"].isin(LABELS) | ~df["new"].isin(LABELS)]
    if len(bad):
        raise ValueError(f"label_corrections: invalid label in row id={bad['id'].iloc[0]}")
    if df["id"].duplicated().any():
        raise ValueError("label_corrections: duplicated id")
    return df


def apply_label_corrections(a_train: pd.DataFrame, extra: pd.DataFrame, corr: pd.DataFrame,
                            protected_ids=None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Relabel Source A training rows (by ``id``) and romanised copies of them (``src_id``, source_dataset
    "youtube_romanised"). A row is changed only when its current label equals ``old``. ``protected_ids`` (default:
    the test split) are never changed. Returns (a_train, extra, report)."""
    from terralens.splits import read_ids

    protected = set(read_ids("test")) if protected_ids is None else set(protected_ids)
    corr = corr[~corr["id"].isin(protected)]
    old, new = dict(zip(corr["id"], corr["old"])), dict(zip(corr["id"], corr["new"]))
    a = a_train.copy()
    hit_a = a["id"].map(old).eq(a["label"]) & ~a["id"].isin(protected)
    a.loc[hit_a, "label"] = a.loc[hit_a, "id"].map(new)
    extra = extra.copy()
    n_extra = 0
    if len(extra) and "src_id" in extra.columns:
        is_copy = extra["source_dataset"].astype(str).eq("youtube_romanised") if "source_dataset" in extra.columns \
            else pd.Series(True, index=extra.index)
        hit_e = is_copy & extra["src_id"].map(old).eq(extra["label"]) & ~extra["src_id"].isin(protected)
        extra.loc[hit_e, "label"] = extra.loc[hit_e, "src_id"].map(new)
        n_extra = int(hit_e.sum())
    report = {"corrections_in_file": int(len(new)), "source_a_rows_changed": int(hit_a.sum()),
              "romanised_copies_changed": n_extra}
    return a, extra, report


def build_training_data(cfg: dict, a_train: pd.DataFrame, held: dict[str, pd.DataFrame],
                        near_dup: bool = True, seed: int | None = None, guarded: pd.DataFrame | None = None) -> dict:
    """{"train": rows for the main stage, "stage1": rows for the first stage (two-stage only, else empty),
    "report": counts}. ``a_train``: Source A training rows of this split (their ids are the only Source A ids whose
    romanised copies may be used). ``held``: {name: frame} of held-out rows (validation fold, test).
    ``guarded``: extra rows already passed through ``guard_extra`` for this split (saves the near-duplicate check
    when several recipes share a split)."""
    seed = cfg.get("seed", 42) if seed is None else seed
    report = {"source_a_train": int(len(a_train))}
    if guarded is None or not cfg.get("extra_train"):
        extra, rep_g = guard_extra(load_extra(cfg.get("extra_train") or []), a_train, held, near_dup)
        report.update(rep_g)
    else:
        extra = guarded
        report["guards"] = "precomputed"
    extra, rep_r = apply_recipe(extra, cfg, seed)
    report["recipe"] = rep_r
    a = a_train.copy()
    if cfg.get("label_corrections"):
        a, extra, report["label_corrections"] = apply_label_corrections(
            a, extra, load_label_corrections(cfg["label_corrections"]))
    extra = extra[COLUMNS + ["source_dataset"]]
    a["source_dataset"] = YOUTUBE
    two_stage = int(cfg.get("two_stage_epochs") or 0)
    if two_stage > 0:
        train, stage1 = a.reset_index(drop=True), extra.reset_index(drop=True)
    else:
        train, stage1 = pd.concat([a, extra], ignore_index=True), extra.iloc[0:0]
    report.update({"two_stage_epochs": two_stage, "train_rows": int(len(train)), "train_mix": mix(train),
                   "train_label": {lab: int((train["label"] == lab).sum()) for lab in LABELS},
                   "stage1_rows": int(len(stage1)), "stage1_mix": mix(stage1) if len(stage1) else None,
                   "extra_rows_used": int(len(extra))})
    return {"train": train, "stage1": stage1, "report": report}


def recipe_from(cfg: dict, path: str | Path) -> dict:
    """Copy the recipe keys (RECIPE_KEYS) of another config into ``cfg`` (e.g. the best Stage-A recipe into QLoRA)."""
    import yaml

    other = yaml.safe_load(_resolve(path).read_text(encoding="utf-8")) or {}
    cfg = dict(cfg)
    for k in RECIPE_KEYS:
        cfg.pop(k, None)
        if k in other:
            cfg[k] = other[k]
    cfg.setdefault("extra_train", [])
    cfg["recipe_from"] = Path(path).as_posix()
    return cfg
