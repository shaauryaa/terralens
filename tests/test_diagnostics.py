"""Tests for the pure helpers in scripts/diagnostics.py."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from terralens.evaluate import against_f1, macro_f1

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("diagnostics", ROOT / "scripts" / "diagnostics.py")
dg = importlib.util.module_from_spec(_spec)
sys.modules["diagnostics"] = dg
_spec.loader.exec_module(dg)


def test_label_counts_and_mix():
    c = dg.label_counts(["None", "None", "Favour", "Against"])
    assert c == {"Favour": 1, "Against": 1, "None": 2, "total": 4}
    assert dg.class_mix(c) == {"Favour": 0.25, "Against": 0.25, "None": 0.5}
    assert dg.prior_ratio({"Favour": 0.2, "Against": 0.4, "None": 0.4},
                          {"Favour": 0.2, "Against": 0.04, "None": 0.76}) == {"Favour": 1.0, "Against": 10.0,
                                                                              "None": 0.53}


def test_grouped_counts_and_videos_with_label():
    df = pd.DataFrame({"label": ["Against", "None", "Favour", "None"], "lang": ["hi", "hi", "bn", "bn"],
                       "video_id": ["v1", "v2", "v3", "v3"]})
    g = dg.grouped_counts(df, ["lang"])
    assert g["hi"]["Against"] == 1 and g["bn"]["total"] == 2
    v = dg.videos_with_label(df, "Against", "lang")
    assert v == {"bn": {"videos_with_label": 0, "videos": 1}, "hi": {"videos_with_label": 1, "videos": 2}}


def test_f1_per_class_matches_evaluate():
    rng = np.random.default_rng(0)
    labels = np.array(["Favour", "Against", "None"])
    y = labels[rng.integers(0, 3, 200)].tolist()
    p = labels[rng.integers(0, 3, 200)].tolist()
    f = dg.f1_per_class(dg.encode(y), dg.encode(p))
    assert f.mean() == pytest.approx(macro_f1(y, p))
    assert f[1] == pytest.approx(against_f1(y, p))


def test_stratified_sample_follows_target():
    strata = ["a"] * 10 + ["b"] * 90
    idx = dg.stratified_sample(strata, {"a": 0.5, "b": 0.5}, 10000, np.random.default_rng(1))
    share_a = np.mean([strata[i] == "a" for i in idx])
    assert len(idx) == 10000 and 0.47 < share_a < 0.53
    with pytest.raises(ValueError):
        dg.stratified_sample(strata, {"c": 1.0}, 10, np.random.default_rng(1))


def test_resampled_scores_reproducible_and_paired():
    y = ["None"] * 20 + ["Favour"] * 10 + ["Against"] * 5
    p = ["None"] * 18 + ["Favour"] * 12 + ["Against"] * 5
    preds = {"a": p, "b": list(p)}
    r1 = dg.resampled_scores(y, preds, y, {"Favour": 1 / 3, "Against": 1 / 3, "None": 1 / 3}, 50, 20, 7)
    r2 = dg.resampled_scores(y, preds, y, {"Favour": 1 / 3, "Against": 1 / 3, "None": 1 / 3}, 50, 20, 7)
    assert r1 == r2 and r1["a"] == r1["b"]
    d = dg.paired_bootstrap_diff(y, p, p, draws=20, seed=3)
    assert d["observed"] == 0 and d["ci95"] == [0.0, 0.0] and d["p_a_better"] == 0.0


def test_majority_vote_tie_break():
    a, b, c = ["Favour", "None", "Against"], ["Favour", "Against", "None"], ["None", "Against", "Favour"]
    assert dg.majority_vote([a, b, c], tie_break=0) == ["Favour", "Against", "Against"]


def test_history_summary_and_length_bucket():
    res = {"history": [{"epoch": 1, "train_loss": 1.0, "val_macro_f1": 0.5},
                       {"epoch": 2, "train_loss": 0.2, "val_macro_f1": 0.6},
                       {"epoch": 3, "train_loss": 0.05, "val_macro_f1": 0.55}],
           "best_epoch": 2, "val": {"macro_f1": 0.6, "against_f1": 0.3}, "test": {"macro_f1": 0.5, "against_f1": 0.2},
           "thresholds": {"offsets": {}, "val_tuned": {"macro_f1": 0.65}, "test_tuned": {"macro_f1": 0.48}}}
    h = dg.history_summary(res)
    assert h["train_loss_at_best"] == 0.2 and h["train_loss_last"] == 0.05 and h["val_minus_test"] == 0.1
    assert h["val_gain_from_offsets"] == 0.05 and h["test_change_from_offsets"] == -0.02
    assert [dg.length_bucket(t) for t in ("a b", " ".join(["w"] * 20), " ".join(["w"] * 31))] == ["1-10", "11-30", "31+"]
