"""Shared fixtures: tiny random models from the local Hugging Face cache, saved through the real save path.

The models are resolved to local snapshot folders (``local_files_only``), so these tests never use the network.
Tests that need them are skipped when the tiny models are not in the cache.
"""

from __future__ import annotations

import numpy as np
import pytest

from terralens import CLAIM, LABEL2ID, LABELS

TINY_ENCODER = "hf-internal-testing/tiny-random-bert"
TINY_DECODER = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def local_snapshot(repo_id: str) -> str:
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(repo_id, local_files_only=True)
    except Exception as e:  # not cached
        pytest.skip(f"{repo_id} not in the local Hugging Face cache ({type(e).__name__})")


def save_tiny_encoder(out_dir, seed: int = 0, labels=LABELS, offsets=None, **card_updates):
    """Tiny BERT classifier with a random head, saved with model_card.json via model_card.save_model_with_card."""
    import json

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from terralens.model_card import CARD_FILE, save_model_with_card

    base = local_snapshot(TINY_ENCODER)
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=3, id2label=dict(enumerate(labels)), label2id={lab: i for i, lab in enumerate(labels)},
        ignore_mismatched_sizes=True, local_files_only=True)
    with torch.no_grad():  # make the head clearly non-uniform so predictions differ between rows
        model.classifier.weight.normal_(0, 2.0)
        model.classifier.bias.normal_(0, 1.0)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    cfg = {"model_name": TINY_ENCODER, "claim": CLAIM, "max_length": 128, "seed": seed, "extra_train": []}
    payload = {"data": {"train": 10, "train_by_source": {"youtube": 10}, "train_label": {"Favour": 3, "Against": 2,
                                                                                           "None": 5}},
               "val": {"n": 5, "macro_f1": 0.5, "against_f1": 0.25, "accuracy": 0.6,
                       "per_class": {lab: {"f1": 0.5} for lab in LABELS}}, "best_epoch": 1}
    save_model_with_card(model, tok, out_dir, cfg, f"tiny_s{seed}", payload)
    if labels != LABELS or offsets is not None or card_updates:
        path = out_dir / CARD_FILE
        card = json.loads(path.read_text(encoding="utf-8"))
        card.update({"labels": list(labels), "offsets": offsets, **card_updates})
        path.write_text(json.dumps(card), encoding="utf-8")
    return out_dir


@pytest.fixture(scope="session")
def tiny_encoder_dir(tmp_path_factory):
    return save_tiny_encoder(tmp_path_factory.mktemp("models") / "tiny_enc", seed=0)


@pytest.fixture(scope="session")
def tiny_encoder_dir_b(tmp_path_factory):
    return save_tiny_encoder(tmp_path_factory.mktemp("models") / "tiny_enc_b", seed=1)


@pytest.fixture(scope="session")
def tiny_predictor(tiny_encoder_dir):
    from terralens.inference import load_predictor

    return load_predictor([str(tiny_encoder_dir)], device="cpu", batch_size=8)


@pytest.fixture(scope="session")
def tiny_decoder_path():
    return local_snapshot(TINY_DECODER)


class KeywordPredictor:
    """Fake predictor: Favour if the text has 'fav', Against if 'aga', else None. Records what it was asked."""

    name = "keyword"

    def __init__(self):
        self.seen = []

    def predict_proba(self, texts):
        texts = list(texts)
        self.seen.extend(texts)
        out = np.full((len(texts), 3), 0.1)
        for i, t in enumerate(texts):
            j = LABEL2ID["Favour"] if "fav" in t else LABEL2ID["Against"] if "aga" in t else LABEL2ID["None"]
            out[i, j] = 0.8
        return out


@pytest.fixture
def keyword_predictor():
    return KeywordPredictor()
