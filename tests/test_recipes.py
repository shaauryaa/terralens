"""Data recipes: extra-data lineage, leakage guards, caps / filters / exclusions, sample and class weights,
two-stage data, and the CV fold and final-fit training paths on a tiny model."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from terralens import LABELS
from terralens import recipes as R
from terralens.models.encoder import load_config

ROOT = Path(__file__).resolve().parents[1]
EXTRA_FILES = ["data/processed/translated.csv", "data/processed/romanised.csv", "data/processed/synthetic.csv"]


def a_frame(ids, labels=None, lang="hi"):
    labels = labels or ["None"] * len(ids)
    return pd.DataFrame({"id": ids, "text": [f"youtube comment {i}" for i in ids], "label": labels, "lang": lang,
                         "script": "latin", "source": "youtube", "video_id": [f"v_{i}" for i in ids], "tags": "[]"})


def write_extra_files(tmp_path, a_ids):
    """translated (two datasets), romanised (copies of Source A rows and of translated rows), synthetic."""
    tr = pd.DataFrame({
        "id": [f"tr_{i}" for i in range(6)],
        "text": [f"translated sentence number {i} about the climate" for i in range(6)],
        "label": ["Against", "Against", "Favour", "None", "Against", "Favour"],
        "lang": "hi", "script": "devanagari", "source": "translated", "video_id": "", "tags": "[]",
        "src_id": [f"en_{i}" for i in range(6)],
        "source_dataset": ["kaggle_climate_sentiment", "gwsd", "gwsd", "gwsd", "kaggle_climate_sentiment",
                           "kaggle_climate_sentiment"]})
    rom = pd.DataFrame({
        "id": [f"rom_{i}" for i in a_ids] + ["rom_tr_0", "rom_tr_1"],
        "text": [f"romanised copy of {i} jalvayu" for i in a_ids] + ["romanised kaggle anti", "romanised gwsd anti"],
        "label": ["Against"] * (len(a_ids) + 2), "lang": "hi", "script": "latin", "source": "romanised",
        "video_id": "", "tags": '["romanised"]',
        "src_id": list(a_ids) + ["tr_0", "tr_1"], "src_source": ["youtube"] * len(a_ids) + ["translated"] * 2})
    syn = pd.DataFrame({"id": ["syn_0", "syn_1"], "text": ["synthetic hard case one", "synthetic hard case two"],
                        "label": ["Against", "None"], "lang": "bn", "script": "bengali", "source": "synthetic",
                        "video_id": "", "tags": "[]"})
    paths = {}
    for name, df in (("translated", tr), ("romanised", rom), ("synthetic", syn)):
        paths[name] = tmp_path / f"{name}.csv"
        df.to_csv(paths[name], index=False)
    return paths


# ------------------------------------------------------------------------------------------------ lineage, guards


def test_load_extra_lineage(tmp_path):
    p = write_extra_files(tmp_path, ["a1", "a2"])
    e = R.load_extra([p["translated"], p["romanised"], p["synthetic"]], translated_path=p["translated"])
    ds = dict(zip(e["id"], e["source_dataset"]))
    assert ds["tr_0"] == "kaggle_climate_sentiment" and ds["tr_1"] == "gwsd"
    assert ds["rom_a1"] == "youtube_romanised"
    assert ds["rom_tr_0"] == "kaggle_climate_sentiment" and ds["rom_tr_1"] == "gwsd"  # inherited from translated
    assert ds["syn_0"] == "synthetic"


def test_romanised_copies_of_held_out_comments_are_dropped(tmp_path):
    """The leakage filter: a romanised copy may only be used if its Source A original is a training comment."""
    p = write_extra_files(tmp_path, ["a1", "a2", "a3", "a4"])
    e = R.load_extra([p["romanised"]], translated_path=p["translated"])
    kept, n = R.filter_source_a_copies(e, allowed_ids=["a1", "a3"])
    assert n == 2
    assert set(kept["id"]) == {"rom_a1", "rom_a3", "rom_tr_0", "rom_tr_1"}  # copies of translated rows unaffected
    kept, n = R.filter_source_a_copies(e, allowed_ids=[])
    assert n == 4 and not kept["id"].str.startswith("rom_a").any()


def test_build_training_data_never_trains_on_a_copy_of_a_validation_comment(tmp_path):
    p = write_extra_files(tmp_path, ["t1", "t2", "v1", "v2"])
    a_train, val = a_frame(["t1", "t2"]), a_frame(["v1", "v2"])
    cfg = {"extra_train": [str(p["romanised"])], "seed": 42}
    data = R.build_training_data(cfg, a_train, {"val_fold": val}, near_dup=False)
    train_ids = set(data["train"]["id"])
    assert {"rom_t1", "rom_t2"} <= train_ids and not {"rom_v1", "rom_v2"} & train_ids
    assert data["report"]["dropped_romanised_copies_of_held_out"] == 2


def test_drop_held_out_exact_and_near_duplicates():
    extra = a_frame(["x1", "x2", "x3"])
    extra["text"] = ["climate change is a hoax by them", "climate change is a hoax by them!!", "totally unrelated"]
    extra["id"] = ["x1", "x2", "x3"]
    held = {"val_fold": a_frame(["h1"])}
    held["val_fold"]["text"] = ["climate change is a hoax by them"]
    kept, rep = R.drop_held_out(extra, held, near_dup=True)
    assert kept["id"].tolist() == ["x3"] and rep == {"exact": 1, "near_dup": 1}
    kept, rep = R.drop_held_out(extra, held, near_dup=False)
    assert kept["id"].tolist() == ["x2", "x3"]


# ------------------------------------------------------------------------------------------------ recipes


def big_extra(n_per=1200, seed=0):
    """Synthetic extra pool: every label in every source dataset, n_per rows each."""
    rows = []
    for ds in ("kaggle_climate_sentiment", "gwsd", "semeval_climate", "climatestance_reddit", "synthetic",
               "youtube_romanised"):
        for lab in LABELS:
            for i in range(n_per if ds in ("kaggle_climate_sentiment", "gwsd") else 40):
                rows.append({"id": f"{ds}_{lab}_{i}", "text": f"{ds} {lab} {i}", "label": lab, "lang": "hi",
                             "script": "latin", "source": "translated", "video_id": "", "tags": "[]",
                             "source_dataset": ds})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("r", ["r0", "r1", "r2", "r3", "r4", "r5"])
def test_recipe_configs_load(r):
    cfg = load_config(ROOT / "configs" / f"cv_mmbert_{r}.yaml")
    assert cfg["exp_id"] == f"cv_mmbert_{r}" and cfg["recipe"] == r
    assert cfg["epochs"] == 5 and cfg["early_stopping_patience"] == 1 and cfg["seed"] == 42
    assert (cfg["extra_train"] == []) == (r == "r0")
    if r != "r0":
        assert cfg["extra_train"] == EXTRA_FILES


def test_r1_caps_give_1500_rows_at_25_10_65():
    cfg = load_config(ROOT / "configs" / "cv_mmbert_r1.yaml")
    out, rep = R.apply_recipe(big_extra(), cfg, seed=42)
    assert len(out) == 1500 and rep["label"] == {"Favour": 375, "Against": 150, "None": 975}
    assert R.mix(out) == {"Favour": 0.25, "Against": 0.1, "None": 0.65}
    again, _ = R.apply_recipe(big_extra(), cfg, seed=42)
    assert again["id"].tolist() == out["id"].tolist()  # seeded


def test_r2_only_against_at_most_600_kaggle_last():
    cfg = load_config(ROOT / "configs" / "cv_mmbert_r2.yaml")
    out, rep = R.apply_recipe(big_extra(), cfg, seed=42)
    assert len(out) == 600 and set(out["label"]) == {"Against"}
    by = out["source_dataset"].value_counts().to_dict()
    # first tier (gwsd 1200 + four smaller sets) fills the cap at random before Kaggle is reached
    assert "kaggle_climate_sentiment" not in by and "youtube_romanised" not in by
    assert by["gwsd"] > 400 and by.get("synthetic", 0) > 0  # one tier: not a strict order inside it
    small = big_extra(n_per=100)  # Against: gwsd 100, four small sets 40 each (260), Kaggle 100
    out, _ = R.apply_recipe(small, cfg, seed=42)
    assert len(out) == 360  # under the cap: everything is kept
    out, _ = R.apply_recipe(small, dict(cfg, extra_caps={"Against": 300}), seed=42)
    by = out["source_dataset"].value_counts().to_dict()
    assert by["gwsd"] == 100 and by["semeval_climate"] == 40 and by["synthetic"] == 40
    assert by["youtube_romanised"] == 40  # second tier, all taken
    assert by["kaggle_climate_sentiment"] == 300 - 260  # Kaggle only fills what is left


def test_r5_drops_only_kaggle_against():
    cfg = load_config(ROOT / "configs" / "cv_mmbert_r5.yaml")
    ex = big_extra()
    out, rep = R.apply_recipe(ex, cfg, seed=42)
    assert rep["excluded"] == 1200
    kag = out[out["source_dataset"] == "kaggle_climate_sentiment"]
    assert set(kag["label"]) == {"Favour", "None"} and len(out) == len(ex) - 1200


def test_extra_exclude_validates_labels():
    with pytest.raises(ValueError):
        R.apply_recipe(big_extra(10), {"extra_exclude": ["gwsd:Anti"]})
    with pytest.raises(ValueError):
        R.apply_recipe(big_extra(10), {"extra_caps": {"Anti": 3}})


def test_r3_sample_and_class_weights():
    cfg = load_config(ROOT / "configs" / "cv_mmbert_r3.yaml")
    a = a_frame([f"a{i}" for i in range(10)], ["None"] * 8 + ["Favour", "Against"])
    extra = big_extra(5)
    train = pd.concat([a, extra.drop(columns="source_dataset")], ignore_index=True)
    w = R.sample_weights(train, cfg["extra_weight"])
    assert (w[:10] == 1.0).all() and np.allclose(w[10:], 0.3)
    assert R.class_weight_labels(train, cfg) == a["label"].tolist()  # class weights from Source A rows only
    assert len(R.class_weight_labels(train, {"class_weights_from": "all"})) == len(train)
    with pytest.raises(ValueError):
        R.class_weight_labels(train, {"class_weights_from": "web"})
    assert (R.sample_weights(train, None) == 1.0).all()


def test_r4_two_stage_puts_extra_rows_in_stage1_only(tmp_path):
    p = write_extra_files(tmp_path, ["t1"])
    cfg = dict(load_config(ROOT / "configs" / "cv_mmbert_r4.yaml"), extra_train=[str(p["translated"]),
                                                                                  str(p["synthetic"])])
    a = a_frame(["t1", "t2"])
    data = R.build_training_data(cfg, a, {"val_fold": a_frame(["v1"])}, near_dup=False)
    assert data["train"]["id"].tolist() == ["t1", "t2"]
    assert len(data["stage1"]) == 8 and set(data["stage1"]["source"]) == {"translated", "synthetic"}
    assert data["report"]["two_stage_epochs"] == 1


def test_recipe_from_copies_only_recipe_keys(tmp_path):
    base = {"exp_id": "cv_qlora_{recipe}", "model_name": "q", "max_length": 192, "recipe": "r0", "extra_train": []}
    cfg = R.recipe_from(base, ROOT / "configs" / "cv_mmbert_r2.yaml")
    assert cfg["recipe"] == "r2" and cfg["extra_only_labels"] == ["Against"] and cfg["max_length"] == 192
    assert cfg["model_name"] == "q" and cfg["recipe_from"].endswith("cv_mmbert_r2.yaml")
    from terralens.models.encoder import resolve_exp_id

    assert resolve_exp_id(cfg) == "cv_qlora_r2"


# ------------------------------------------------------------------------------------------------ loss


def test_weighted_ce_equals_torch_loss_with_unit_weights_and_downweights_extras():
    torch = pytest.importorskip("torch")
    from terralens.models.encoder import loss_from_logits, weighted_ce

    torch.manual_seed(0)
    logits, y = torch.randn(8, 3), torch.tensor([0, 1, 2, 2, 2, 1, 0, 2])
    cw = torch.tensor([1.5, 4.0, 0.5])
    ref = torch.nn.CrossEntropyLoss(weight=cw)(logits, y)
    assert torch.allclose(weighted_ce(logits, y, cw), ref)
    assert torch.allclose(weighted_ce(logits, y, cw, torch.ones(8)), ref)
    sw = torch.tensor([1, 1, 1, 1, 0.3, 0.3, 0.3, 0.3])
    manual = (sw * torch.nn.functional.cross_entropy(logits, y, weight=cw, reduction="none")).sum() / (sw * cw[y]).sum()
    assert torch.allclose(weighted_ce(logits, y, cw, sw), manual)
    gold = [LABELS[i] for i in y.tolist()]
    assert loss_from_logits(logits.numpy(), gold, cw.numpy()) == pytest.approx(float(ref), abs=1e-5)


# ------------------------------------------------------------------------------------------------ training paths


@pytest.fixture
def fake_pool(monkeypatch, tmp_path):
    """A 40-comment pool in 5 folds + fake splits, so the fold and final-fit paths run without the private data."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(40):
        lab = LABELS[i % 3]
        rows.append({"id": f"c{i}", "text": f"{lab.lower()} comment number {i} " + "x" * int(rng.integers(1, 5)),
                     "label": lab, "lang": "hi" if i % 2 else "bn", "script": "latin", "source": "youtube",
                     "video_id": f"v{i // 4}", "tags": "[]", "fold": (i // 4) % 5})
    pool = pd.DataFrame(rows)
    import terralens.cv as cvmod
    import terralens.models.encoder as enc

    monkeypatch.setattr(cvmod, "load_cv_pool", lambda path=None: pool.copy())
    splits = {"train": pool[pool["fold"] < 3].drop(columns="fold").reset_index(drop=True),
              "val": pool[pool["fold"] == 3].drop(columns="fold").reset_index(drop=True),
              "test": pool[pool["fold"] == 4].drop(columns="fold").reset_index(drop=True)}
    monkeypatch.setattr(enc, "load_splits", lambda **kw: {k: v.copy() for k, v in splits.items()})
    p = write_extra_files(tmp_path, ["c0", "c12"])  # c12 is in fold 3
    return pool, p


def tiny_cfg(model_path, extra):
    from terralens.models.encoder import DEFAULTS

    cfg = dict(DEFAULTS)
    cfg.update({"exp_id": "cv_tiny_{recipe}", "recipe": "r9", "model_name": model_path, "epochs": 2,
                "early_stopping_patience": 1, "batch_size": 8, "eval_batch_size": 16, "n_boot": 20,
                "extra_train": [str(x) for x in extra], "extra_weight": 0.3, "class_weights_from": "youtube",
                "cost": 1, "near_dup_check": False})
    return cfg


def test_train_fold_writes_oof_probabilities_and_fold_json(fake_pool, tmp_path):
    from conftest import TINY_ENCODER, local_snapshot

    from terralens.models.encoder import train_fold

    pool, p = fake_pool
    cfg = tiny_cfg(local_snapshot(TINY_ENCODER), [p["romanised"]])
    out = train_fold(cfg, 3, "unused.csv", results_dir=tmp_path / "res")
    oof = pd.read_csv(tmp_path / "res" / "predictions" / "cv" / "cv_tiny_r9_fold3.csv", dtype=str)
    assert set(oof["id"]) == set(pool.loc[pool["fold"] == 3, "id"])  # only the validation fold is scored
    probs = oof[[f"prob_{lab}" for lab in LABELS]].astype(float).sum(axis=1)
    assert np.allclose(probs, 1.0, atol=1e-4) and set(oof["fold"]) == {"3"}
    js = json.loads((tmp_path / "res" / "cv" / "cv_tiny_r9_fold3.json").read_text())
    assert js["kind"] == "cv_fold" and js["fold"] == 3 and js["best_epoch"] in (1.0, 2.0)
    assert {"train_loss", "val_loss", "val_macro_f1", "val_against_f1"} <= set(js["history"][0])
    assert "loss_gap" in js["best"] and js["cost"] == 1
    # romanised copy of c12 (validation fold 3) is not trained on; the copy of c0 is
    assert js["data"]["recipe_report"]["dropped_romanised_copies_of_held_out"] == 1
    assert out["data"]["train_by_source"]["romanised"] == 3  # rom_c0 + 2 copies of translated rows


def test_train_final_all_saves_model_with_card_note(fake_pool, tmp_path):
    from conftest import TINY_ENCODER, local_snapshot

    from terralens.inference import load_predictor
    from terralens.models.encoder import train_final

    pool, p = fake_pool
    cfg = tiny_cfg(local_snapshot(TINY_ENCODER), [p["synthetic"]])
    cfg["two_stage_epochs"] = 1
    payload = train_final(cfg, "all", 1.5, results_dir=tmp_path / "res", save_model_dir=str(tmp_path / "m"))
    assert payload["data"]["source_a_rows"] == 40 and payload["early_stopping"] is False
    assert [h["stage"] for h in payload["history"]] == ["stage1", "main", "main"]  # 1 + 1.5 epochs
    card = json.loads((tmp_path / "m" / "cv_tiny_r9" / "model_card.json").read_text())
    assert "ALL labelled" in card["training_note"] and card["offsets"] is None
    assert "train+val+test" in card["training_data"]["sources"][0]
    assert (tmp_path / "res" / "final_fit_cv_tiny_r9.json").exists()
    pred = load_predictor([str(tmp_path / "m" / "cv_tiny_r9")], device="cpu")
    assert pred.predict_proba(["climate is real"]).shape == (1, 3)


def test_train_final_test_check_scores_test_once(fake_pool, tmp_path):
    from conftest import TINY_ENCODER, local_snapshot

    from terralens.models.encoder import train_final

    pool, p = fake_pool
    cfg = tiny_cfg(local_snapshot(TINY_ENCODER), [])
    challenge = a_frame([f"ch{i}" for i in range(9)], [LABELS[i % 3] for i in range(9)])
    challenge.to_csv(tmp_path / "challenge.csv", index=False)
    cfg["final_extra_eval"] = {"challenge": str(tmp_path / "challenge.csv"), "test_noisy": str(tmp_path / "nope.csv")}
    payload = train_final(cfg, "test-check", 1, results_dir=tmp_path / "res")
    assert payload["data"]["source_a_rows"] == 32 and payload["test"]["n"] == 8
    assert payload["test"]["ci95_video"]["unit"] == "video" and "by_lang" in payload["test"]
    assert payload["test"]["balanced_prior"]["draws"] == cfg["n_boot"] and 0 <= payload["test"]["balanced_prior"]["mean"] <= 1
    ch = payload["extra_eval"]["challenge"]
    assert ch["n"] == 9 and "macro_f1" in ch and "balanced_prior" in ch
    assert payload["extra_eval"]["test_noisy"]["status"] == "file not found"
    saved = json.loads((tmp_path / "res" / "final_test_check.json").read_text())
    assert saved["extra_eval"]["challenge"]["n"] == 9 and "balanced_prior" in saved["test"]
    with pytest.raises(SystemExit, match="once"):
        train_final(cfg, "test-check", 1, results_dir=tmp_path / "res")


def test_safety_net_model_card(fake_pool, tmp_path):
    from conftest import TINY_ENCODER, local_snapshot

    from terralens.models.encoder import train_final

    cfg = tiny_cfg(local_snapshot(TINY_ENCODER), [])
    cfg["exp_suffix"] = "_safetynet"
    train_final(cfg, "all", 1, results_dir=tmp_path / "res", save_model_dir=str(tmp_path / "m"), role="safety_net")
    card = json.loads((tmp_path / "m" / "cv_tiny_r9_safetynet" / "model_card.json").read_text())
    assert card["role"] == "safety_net" and card["training_note"].startswith("SAFETY-NET MODEL, NOT THE SELECTED")
    assert "SAFETY-NET MODEL" in (tmp_path / "m" / "cv_tiny_r9_safetynet" / "README.md").read_text(encoding="utf-8")


def test_stratified_cap_on_extra_rows():
    ex = big_extra(100)  # 6 datasets x 3 labels; kaggle and gwsd 100 per label, the others 40
    out, rep = R.apply_recipe(ex, {"extra_max_rows": 250}, seed=7)
    assert len(out) == 250 and rep["extra_max_rows"] == 250 and rep["rows_before_max_rows"] == len(ex)
    share_in = ex.groupby(["label", "source_dataset"]).size() / len(ex)
    share_out = out.groupby(["label", "source_dataset"]).size() / len(out)
    assert (share_out - share_in).abs().max() < 0.01  # proportional to each label x source_dataset group
    again, _ = R.apply_recipe(ex, {"extra_max_rows": 250}, seed=7)
    assert again["id"].tolist() == out["id"].tolist()
    same, rep = R.apply_recipe(ex, {"extra_max_rows": 10_000}, seed=7)
    assert len(same) == len(ex) and "extra_max_rows" not in rep


def test_class_weights_and_priority_in_recipe_configs():
    cfg = {r: load_config(ROOT / "configs" / f"cv_mmbert_{r}.yaml") for r in ("r1", "r2", "r5")}
    assert cfg["r1"]["class_weights_from"] == "youtube" and cfg["r2"]["class_weights_from"] == "youtube"
    assert cfg["r5"]["class_weights_from"] == "all"
    assert cfg["r1"]["extra_priority"] == cfg["r2"]["extra_priority"]
    assert cfg["r1"]["extra_priority"][-1] == ["kaggle_climate_sentiment"]
    out, _ = R.apply_recipe(big_extra(), cfg["r1"], seed=42)
    assert (out.loc[out["label"] == "Against", "source_dataset"] != "kaggle_climate_sentiment").all()


def test_extra_max_rows_survives_recipe_from_on_the_command_line():
    from terralens.models.encoder import apply_cli_recipe

    cfg = apply_cli_recipe({"exp_id": "q", "model_name": "m", "extra_train": []}, "configs/cv_mmbert_r3.yaml")
    assert "extra_max_rows" not in cfg  # the CLI sets it after recipe_from (encoder.main, final_fit.main)
