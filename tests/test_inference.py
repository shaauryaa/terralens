"""Model loading for prediction: model cards, label order, offsets, ensembles, QLoRA adapters."""

import json
import warnings

import numpy as np
import pytest

from terralens import CLAIM, LABELS
from terralens.inference import EnsemblePredictor, load_predictor, predict_labels_from_proba, resolve_model_dir
from terralens.model_card import CARD_FILE, card_offsets, read_card, render_hub_readme
from terralens.preprocess import TEXT_TRANSFORM_VERSION

from conftest import save_tiny_encoder

TEXTS = ["global warming is real", "জলবায়ু পরিবর্তন একটি গুরুতর সমস্যা", "ye sab jhooth hai bhai 🔥",
         "जलवायु परिवर्तन बकवास है", "ok"]


def test_saved_folder_has_weights_tokenizer_card_and_readme(tiny_encoder_dir):
    names = {p.name for p in tiny_encoder_dir.iterdir()}
    assert {"model.safetensors", "config.json", "tokenizer_config.json", CARD_FILE, "README.md"} <= names
    card = read_card(tiny_encoder_dir)
    assert card["model_type"] == "encoder" and card["labels"] == LABELS and card["offsets"] is None
    assert card["text_transform"] == TEXT_TRANSFORM_VERSION and card["claim"] == CLAIM
    assert card["max_length"] == 128 and card["input_format"] == "pair"
    for key in ("base_model", "training_data", "seed", "exp_id", "val_metrics", "git_commit", "created"):
        assert key in card
    readme = (tiny_encoder_dir / "README.md").read_text(encoding="utf-8")
    assert "| Macro F1 | 0.5000 |" in readme and "| Against F1 | 0.2500 |" in readme


def test_probabilities_rows_sum_to_one_and_batching_does_not_change_them(tiny_predictor):
    p_all = tiny_predictor.predict_proba(TEXTS)
    assert p_all.shape == (len(TEXTS), 3) and np.allclose(p_all.sum(axis=1), 1)
    p_one = np.vstack([tiny_predictor.predict_proba([t]) for t in TEXTS])
    assert np.allclose(p_all, p_one, atol=1e-5)
    assert len(set(predict_labels_from_proba(p_all))) >= 1


def test_label_order_comes_from_card(tmp_path, tiny_encoder_dir):
    permuted = ["None", "Favour", "Against"]
    d = save_tiny_encoder(tmp_path / "perm", seed=0, labels=permuted)  # same weights as tiny_encoder_dir
    p_std = load_predictor([str(tiny_encoder_dir)], device="cpu").predict_proba(TEXTS)
    m = load_predictor([str(d)], device="cpu")
    z = m.logits(TEXTS)  # head order = permuted
    e = np.exp(z - z.max(axis=1, keepdims=True))
    e /= e.sum(axis=1, keepdims=True)
    p = m.predict_proba(TEXTS)
    for j, lab in enumerate(LABELS):
        assert np.allclose(p[:, j], e[:, permuted.index(lab)])
    assert np.allclose(p_std, load_predictor([str(tiny_encoder_dir)], device="cpu").predict_proba(TEXTS))


def test_card_and_config_label_disagreement_is_an_error(tmp_path):
    d = save_tiny_encoder(tmp_path / "bad", seed=0)
    card = json.loads((d / CARD_FILE).read_text(encoding="utf-8"))
    card["labels"] = ["Against", "Favour", "None"]
    (d / CARD_FILE).write_text(json.dumps(card), encoding="utf-8")
    with pytest.raises(ValueError, match="disagrees"):
        load_predictor([str(d)], device="cpu")


def test_bad_cards_are_rejected(tmp_path):
    d = save_tiny_encoder(tmp_path / "c", seed=0)
    card = json.loads((d / CARD_FILE).read_text(encoding="utf-8"))
    for change, msg in [({"labels": ["Favor", "Against", "None"]}, "labels"),
                        ({"model_type": "tfidf"}, "model_type"),
                        ({"text_transform": "clean_text-v0"}, "text transform")]:
        (d / CARD_FILE).write_text(json.dumps({**card, **change}), encoding="utf-8")
        with pytest.raises(ValueError, match=msg):
            load_predictor([str(d)], device="cpu")
    (d / CARD_FILE).unlink()
    with pytest.raises(ValueError, match="model_card.json"):
        load_predictor([str(d)], device="cpu")


def test_offsets_default_to_none_and_warn(tmp_path, tiny_encoder_dir):
    assert read_card(tiny_encoder_dir)["offsets"] is None
    base = load_predictor([str(tiny_encoder_dir)], device="cpu").predict_proba(TEXTS)
    off = {"Favour": 0.0, "Against": 3.0, "None": 0.0}
    d = save_tiny_encoder(tmp_path / "off", seed=0, offsets=off)
    assert card_offsets(read_card(d)) == [0.0, 3.0, 0.0]
    with pytest.warns(UserWarning, match="NOT applied"):
        plain = load_predictor([str(d)], device="cpu")
    assert np.allclose(plain.predict_proba(TEXTS), base, atol=1e-6)
    with pytest.warns(UserWarning, match="ARE applied"):
        shifted = load_predictor([str(d)], device="cpu", apply_offsets=True).predict_proba(TEXTS)
    assert (shifted[:, LABELS.index("Against")] > base[:, LABELS.index("Against")]).all()
    zero = save_tiny_encoder(tmp_path / "zero", seed=0, offsets=[0, 0, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_predictor([str(zero)], device="cpu")  # all-zero offsets: no warning


def test_ensemble_of_two_models_averages_probabilities(tiny_encoder_dir, tiny_encoder_dir_b, tmp_path):
    a = load_predictor([str(tiny_encoder_dir)], device="cpu").predict_proba(TEXTS)
    b = load_predictor([str(tiny_encoder_dir_b)], device="cpu").predict_proba(TEXTS)
    assert not np.allclose(a, b)
    ens = load_predictor([str(tiny_encoder_dir), str(tiny_encoder_dir_b)], device="cpu")
    assert isinstance(ens, EnsemblePredictor)
    assert np.allclose(ens.predict_proba(TEXTS), (a + b) / 2, atol=1e-6)
    spec = tmp_path / "ens"
    spec.mkdir()
    (spec / "ensemble.json").write_text(json.dumps({"members": [
        {"model": str(tiny_encoder_dir), "weight": 3}, {"model": str(tiny_encoder_dir_b), "weight": 1}]}))
    weighted = load_predictor([str(spec)], device="cpu")
    assert np.allclose(weighted.predict_proba(TEXTS), 0.75 * a + 0.25 * b, atol=1e-6)


def test_resolve_model_dir(tmp_path):
    assert resolve_model_dir(tmp_path) == tmp_path
    with pytest.raises(ValueError, match="no such local folder"):
        resolve_model_dir(tmp_path / "a" / "b")
    f = tmp_path / "f.txt"
    f.write_text("x")
    with pytest.raises(ValueError, match="expected a folder"):
        resolve_model_dir(f)


def test_hub_readme_lists_metrics_from_card():
    card = {"model_type": "qlora", "base_model": "Qwen/Qwen3-4B", "claim": CLAIM, "max_length": 160,
            "labels": LABELS, "text_transform": TEXT_TRANSFORM_VERSION, "offsets": None, "exp_id": "e4_qlora",
            "input_format": "prompt", "val_metrics": {"n": 522, "macro_f1": 0.6871, "against_f1": 0.5,
                                                       "accuracy": 0.86, "per_class_f1": {"Favour": 0.6}},
            "training_data": {"sources": ["a.csv"], "rows": 100}}
    text = render_hub_readme(card)
    assert "library_name: peft" in text and "base_model: Qwen/Qwen3-4B" in text
    assert "| Macro F1 | 0.6871 |" in text and "| F1 Favour | 0.6000 |" in text and "| F1 Against | n/a |" in text


def test_qlora_adapter_saves_head_and_reloads_on_cpu(tmp_path, tiny_decoder_path):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, DataCollatorWithPadding

    from terralens.model_card import save_model_with_card
    from terralens.model_inputs import encode_raw
    from terralens.models.encoder import load_qlora_model

    cfg = {"model_name": tiny_decoder_path, "claim": CLAIM, "max_length": 160, "seed": 42, "extra_train": [],
           "qlora": {"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj", "v_proj"]}}
    tok = AutoTokenizer.from_pretrained(tiny_decoder_path)
    torch.manual_seed(0)
    model = load_qlora_model(cfg, tok, torch.device("cpu"))
    with torch.no_grad():  # a "trained" head and adapter: must survive save / load
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.5)
    model.eval()
    enc = encode_raw(tok, CLAIM, TEXTS, 160, prompt=True)
    batch = DataCollatorWithPadding(tok)([{k: enc[k][i] for k in enc.keys()} for i in range(len(TEXTS))])
    with torch.no_grad():
        ref = model(**batch).logits.float().numpy()
    out = save_model_with_card(model, tok, tmp_path / "q", cfg, "tiny_qlora", None)
    names = {p.name for p in out.iterdir()}
    assert {"adapter_config.json", "adapter_model.safetensors", CARD_FILE, "README.md"} <= names
    assert "model.safetensors" not in names  # adapter only, not a merged model
    assert any("score" in k for k in load_file(out / "adapter_model.safetensors"))
    card = read_card(out)
    assert card["model_type"] == "qlora" and card["input_format"] == "prompt" and card["max_length"] == 160
    pred = load_predictor([str(out)], device="cpu")
    assert np.allclose(pred.logits(TEXTS), ref, atol=1e-4)
