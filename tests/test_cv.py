"""Cross-validation: fold assignment, video bootstrap, balanced prior, selection rule, ensembles."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from terralens import LABELS
from terralens import cv

ROOT = Path(__file__).resolve().parents[1]


def toy_pool(n_videos=40, per_video=12, seed=0):
    """Pool with videos in both languages; Against concentrated in a few videos (as in the real data)."""
    rng = np.random.default_rng(seed)
    rows = []
    for v in range(n_videos):
        lang = "hi" if v % 2 == 0 else "bn"
        for i in range(per_video):
            r = rng.random()
            lab = "Against" if (v % 4 == 0 and i < 4) else ("Favour" if r < 0.25 else "None")
            rows.append({"id": f"v{v}_c{i}", "video_id": f"v{v}", "lang": lang, "label": lab})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ folds


def test_assign_cv_folds_keeps_each_video_in_one_fold():
    df = toy_pool()
    fold = cv.assign_cv_folds(df, seed=42)
    assert set(fold) == set(range(cv.N_FOLDS))
    per_video = pd.Series(fold).groupby(df["video_id"]).nunique()
    assert (per_video == 1).all()


def test_check_folds_rules():
    df = toy_pool()
    fold = cv.assign_cv_folds(df, seed=42)
    ok, info = cv.check_folds(df, fold, min_against=1)
    assert ok and all(set(i["langs"]) == {"bn", "hi"} for i in info.values())
    ok, _ = cv.check_folds(df, fold, min_against=10_000)
    assert not ok
    only_hi = fold.copy()
    only_hi[(df["lang"] == "bn").to_numpy() & (fold == 0)] = 1  # fold 0 loses its Bengali rows
    ok, info = cv.check_folds(df, only_hi, min_against=0)
    assert not ok and info[0]["langs"] == ["hi"]


def test_bengali_rule_only_applies_when_possible():
    df = toy_pool()
    df.loc[(df["lang"] == "bn") & (df["label"] == "Against"), "label"] = "None"  # no Bengali Against at all
    fold = cv.assign_cv_folds(df, seed=42)
    ok, _ = cv.check_folds(df, fold, min_against=0)
    assert ok  # rule relaxed: the pool has fewer than 5 Bengali videos with Against


def test_choose_cv_seed_logs_every_seed_tried():
    df = toy_pool()
    seed, fold, tried = cv.choose_cv_seed(df, seeds=range(42, 45), min_against=1)
    assert seed == 42 and tried[0]["seed"] == 42 and len(fold) == len(df)
    seed, fold, tried = cv.choose_cv_seed(df, seeds=range(42, 45), min_against=10_000)
    assert seed is None and fold is None and [t["seed"] for t in tried] == [42, 43, 44]


def test_committed_cv_folds_match_the_fixed_splits():
    """data/splits/cv_folds.csv: exactly the train + val ids, no test id, no video in two folds, 5 folds."""
    path = ROOT / "data" / "splits" / "cv_folds.csv"
    folds = cv.read_cv_folds(path)
    read = lambda n: {x.strip() for x in (ROOT / "data" / "splits" / f"{n}_ids.txt").read_text().split()}  # noqa: E731
    assert set(folds["id"]) == read("train") | read("val")
    assert not set(folds["id"]) & read("test")
    assert folds["id"].is_unique and sorted(folds["fold"].unique()) == list(range(5))
    assert (folds.groupby("video_id")["fold"].nunique() == 1).all()
    assert set(folds.columns) == {"id", "video_id", "lang", "label", "fold"}  # ids and labels only, no text
    for k, part in folds.groupby("fold"):
        assert set(part["lang"]) == {"hi", "bn"} and (part["label"] == "Against").sum() >= 10


def test_load_cv_pool_refuses_test_ids(tmp_path, monkeypatch):
    test_id = (ROOT / "data" / "splits" / "test_ids.txt").read_text().split()[0]
    pd.DataFrame({"id": [test_id], "video_id": ["v"], "lang": ["hi"], "label": ["None"], "fold": [0]}).to_csv(
        tmp_path / "f.csv", index=False)
    with pytest.raises(ValueError, match="test ids"):
        cv.load_cv_pool(tmp_path / "f.csv")


# ------------------------------------------------------------------------------------------------ metrics


def test_video_bootstrap_resamples_videos_not_comments():
    # two videos: v1 all correct, v2 all wrong -> every draw has 0, 1 or 2 copies of each video
    gold = ["Favour"] * 10 + ["None"] * 10
    pred = ["Favour"] * 10 + ["Favour"] * 10
    vids = ["v1"] * 10 + ["v2"] * 10
    out = cv.video_bootstrap(gold, pred, vids, draws=500, seed=1)
    assert out["n_videos"] == 2 and out["unit"] == "video"
    lo, hi = out["accuracy"]
    assert lo == 0.0 and hi == 1.0  # a draw with only v2 gives accuracy 0, only v1 gives 1
    comment_level = {round(x, 4) for x in [0.0, 0.5, 1.0]}
    assert {lo, hi} <= comment_level


def test_video_bootstrap_matches_point_estimate_for_perfect_predictions():
    gold = ["Favour", "Against", "None"] * 5
    out = cv.video_bootstrap(gold, gold, [f"v{i % 5}" for i in range(15)], draws=200)
    assert out["macro_f1"] == [1.0, 1.0] and out["against_f1"] == [1.0, 1.0]


def test_balanced_prior_macro_f1():
    gold = ["None"] * 90 + ["Favour"] * 8 + ["Against"] * 2
    perfect = cv.balanced_prior_macro_f1(gold, gold, draws=100, seed=3)
    assert perfect["mean"] == 1.0 and perfect["rows_per_class"] == 33
    majority = cv.balanced_prior_macro_f1(gold, ["None"] * 100, draws=100, seed=3)
    assert majority["mean"] == pytest.approx(1 / 6, abs=1e-3)  # F1(None) = 0.5 under a 1/3 share, others 0
    again = cv.balanced_prior_macro_f1(gold, ["None"] * 100, draws=100, seed=3)
    assert again == majority  # fixed seed


def test_reweighted_macro_f1_ignores_class_frequency():
    gold = ["None"] * 90 + ["Favour"] * 10
    pred = ["None"] * 90 + ["None"] * 10
    assert cv.reweighted_macro_f1(gold, pred) == pytest.approx(cv.reweighted_macro_f1(
        ["None"] * 9 + ["Favour"] * 1, ["None"] * 10))


def test_selection_score_is_mean_of_pooled_and_balanced():
    assert cv.selection_score(0.70, 0.60) == 0.65


def test_paired_difference_of_identical_predictions_is_zero():
    gold = ["Favour", "Against", "None"] * 4
    pred = ["Favour", "None", "None"] * 4
    out = cv.paired_difference(gold, pred, pred, [f"v{i % 4}" for i in range(12)], draws=100)
    assert out["selection_proxy"]["ci95"] == [0.0, 0.0] and not out["selection_proxy"]["excludes_0"]


# ------------------------------------------------------------------------------------------------ selection rule


def _paired(lo, hi):
    return {"selection_proxy": {"ci95": [lo, hi], "mean": (lo + hi) / 2}}


@pytest.mark.parametrize("gain,ci,wins,expected", [
    (0.005, (0.001, 0.01), 5, False),   # gain below 0.01: never enough
    (0.02, (0.001, 0.04), 2, True),     # CI excludes 0
    (0.02, (-0.01, 0.05), 4, True),     # CI includes 0 but 4 of 5 folds
    (0.02, (-0.01, 0.05), 3, False),    # neither
    (0.0099, (0.001, 0.02), 5, False),
])
def test_beats_rule(gain, ci, wins, expected):
    ok, why = cv.beats(0.6 + gain, 0.6, _paired(*ci), {"wins": wins, "folds": 5})
    assert ok is expected and why


def test_required_fold_wins_for_partial_runs():
    assert cv.required_fold_wins(5) == 4 and cv.required_fold_wins(3) == 3 and cv.required_fold_wins(2) == 2


def test_select_visits_cheapest_first_and_needs_a_win_to_switch():
    cands = [{"exp_id": "big", "selection_score": 0.70, "cost": 10},
             {"exp_id": "r0", "selection_score": 0.66, "cost": 0},
             {"exp_id": "r1", "selection_score": 0.665, "cost": 1}]

    def compare(a, b):  # pretend paired evidence is always strong: only the 0.01 gain matters
        return cv.beats(a["selection_score"], b["selection_score"], _paired(0.01, 0.02), {"wins": 5, "folds": 5})

    out = cv.select(cands, compare)
    assert out["visit_order"] == ["r0", "r1", "big"]
    assert out["steps"][0]["beats"] is False  # r1 is only +0.005 over r0: keep the cheaper r0
    assert out["chosen"] == "big"            # big is +0.04 over r0


def test_select_keeps_cheaper_when_evidence_is_weak():
    cands = [{"exp_id": "r0", "selection_score": 0.60, "cost": 0},
             {"exp_id": "big", "selection_score": 0.65, "cost": 10}]
    out = cv.select(cands, lambda a, b: cv.beats(a["selection_score"], b["selection_score"], _paired(-0.02, 0.1),
                                                 {"wins": 3, "folds": 5}))
    assert out["chosen"] == "r0"


def test_fold_wins_counts_folds():
    gold = ["Favour", "None"] * 10
    folds = [i % 5 for i in range(20)]
    better = gold
    worse = ["None"] * 20
    w = cv.fold_wins(gold, better, worse, folds)
    assert w["wins"] == 5 and w["folds"] == 5


# ------------------------------------------------------------------------------------------------ ensembles


def test_average_probs_and_weights():
    a = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    b = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    assert np.allclose(cv.average_probs([a, b]), [[0.5, 0, 0.5], [0, 0.5, 0.5]])
    assert np.allclose(cv.average_probs([a, b], [3, 1]), [[0.75, 0, 0.25], [0, 0.75, 0.25]])
    with pytest.raises(ValueError):
        cv.average_probs([a, b], [1])


def test_weight_grid_on_the_simplex():
    g2, g3 = cv.weight_grid(2, 0.1), cv.weight_grid(3, 0.1)
    assert len(g2) == 9 and len(g3) == 36
    assert all(abs(sum(w) - 1) < 1e-9 and min(w) > 0 for w in g2 + g3)


def test_nested_cv_weights_never_use_the_scored_fold():
    # member A is right on folds 0-3 and wrong on fold 4; member B the opposite.
    gold = np.array(["Favour", "None", "Against"] * 10, dtype=object)
    folds = np.repeat(np.arange(5), 6)
    onehot = {lab: np.eye(3)[i] for i, lab in enumerate(LABELS)}
    wrong = {"Favour": "None", "None": "Against", "Against": "Favour"}
    pa = np.array([onehot[g] if f < 4 else onehot[wrong[g]] for g, f in zip(gold, folds)])
    pb = np.array([onehot[wrong[g]] if f < 4 else onehot[g] for g, f in zip(gold, folds)])
    proba, chosen = cv.nested_cv_weights(gold, [pa, pb], folds)
    # for fold 4 the weights come from folds 0-3, where A is right: A gets the larger weight, so fold 4 is wrong
    assert chosen["4"][0] > chosen["4"][1]
    pred4 = cv.proba_to_labels(proba[folds == 4])
    assert all(p != g for p, g in zip(pred4, gold[folds == 4]))


def test_one_hot_and_write_oof(tmp_path):
    df = pd.DataFrame({"id": ["a", "b"], "video_id": ["v", "w"], "label": ["None", "Favour"], "lang": ["hi", "bn"],
                       "script": ["latin", "bengali"]})
    p = cv.write_oof(tmp_path / "x_fold0.csv", df, 0, ["None", "Against"], cv.one_hot(["None", "Against"]))
    out = pd.read_csv(p)
    assert list(out.columns) == ["id", "video_id", "fold", "gold", "pred", "lang", "script", "prob_Favour",
                                 "prob_Against", "prob_None"]
    assert out[["prob_Favour", "prob_Against", "prob_None"]].sum(axis=1).tolist() == [1.0, 1.0]
    assert "text" not in out.columns
