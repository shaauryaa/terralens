import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_paper_figures", ROOT / "scripts" / "make_paper_figures.py")
mpf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mpf)


def test_dry_run_reads_every_input_and_draws_nothing(tmp_path, capsys):
    assert mpf.main(["--limit", "1", "--out-dir", str(tmp_path)]) == 0
    assert list(tmp_path.iterdir()) == []
    out = capsys.readouterr().out
    assert "dry run, nothing drawn" in out
    expected = mpf.input_files()
    assert all(p.exists() for p in expected)
    assert set(mpf.READ) == set(expected)
    for name in ("fig_recipes.pdf", "fig_models.pdf", "fig_confusion.pdf", "fig_robustness.pdf", "fig_data.pdf"):
        assert name in out


def test_confusion_orientation_outer_key_is_predicted():
    d = mpf.confusion_data()
    assert d["orientation"] == {"local_only": "outer_is_predicted", "gemini_hybrid": "outer_is_predicted"}
    (_, local, _), (_, hybrid, _) = d["panels"]
    assert [sum(r) for r in local] == [156, 21, 361]   # gold rows sum to the test support
    assert [sum(r) for r in hybrid] == [156, 21, 361]


def test_confusion_orientation_detects_gold_outer_and_rejects_nonsense():
    labels = mpf.LABELS
    gold_outer = {"Favour": {"Favour": 8, "Against": 1, "None": 1}, "Against": {"Favour": 0, "Against": 2, "None": 2},
                  "None": {"Favour": 2, "Against": 0, "None": 4}}
    support = {c: sum(gold_outer[c].values()) for c in labels}
    pred_n = {c: sum(gold_outer[g][c] for g in labels) for c in labels}
    block = {"confusion_matrix": gold_outer,
             "per_class": {"support": support, "recall": {c: gold_outer[c][c] / support[c] for c in labels},
                           "precision": {c: gold_outer[c][c] / pred_n[c] for c in labels}}}
    assert mpf.confusion_orientation(block) == "outer_is_gold"
    assert mpf.gold_by_pred(block)[0] == [8, 1, 1]
    block["per_class"]["precision"]["Favour"] = 0.123
    with pytest.raises(ValueError):
        mpf.confusion_orientation(block)


def test_values_match_paper_formatting():
    rec = mpf.recipe_data()
    r = {d["recipe"]: d for d in rec["rows"]}
    assert rec["chosen"] == "cv_mmbert_r5"
    assert mpf.f3(r["R0"]["balanced"]) == "0.553" and mpf.f3(r["R5"]["balanced"]) == "0.648"
    assert mpf.f3(r["R0"]["macro_f1"]) == "0.601" and mpf.f3(r["R2"]["ci"][1]) == "0.643"  # as in Table tab:cv
    mod = mpf.model_data()
    assert mod["chosen"] == "ens_mmbert_qlora_nested"
    scores = [d["macro_f1"] for d in mod["rows"]]
    assert scores == sorted(scores)
    hollow = {d["exp_id"] for d in mod["rows"] if not d["all_folds"]}
    assert hollow == {"cv_qlora_r5", "ens_mmbert_qlora_nested", "ens3_nested"}


def test_robustness_groups_and_phenomena():
    d = mpf.robustness_data()
    assert d["categories"][:3] == ["clean", "noisy", "challenge"]
    assert {"implicit", "negation", "sarcasm", "topic_not_target"} <= set(d["categories"])
    qlora, bcd, hosted = d["groups"]
    assert qlora["values"]["implicit"][1] is None and bcd["values"]["implicit"][1] is not None  # SD only for seeds
    assert set(hosted["values"]) == {"clean", "noisy", "challenge"}
