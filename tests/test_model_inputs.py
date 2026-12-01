"""Training and prediction must give the model identical inputs for the same comment."""

import pandas as pd
import pytest

from terralens import CLAIM
from terralens.model_inputs import PROMPT_RESERVE, encode_inputs, encode_raw
from terralens.models.encoder import PairDataset
from terralens.preprocess import clean_text, model_text
from terralens.splits import normalise_frame

RAW = [
    "Global warming is a hoax!!!!! https://t.co/abc @someuser",
    "जलवायु परिवर्तन बहुत गंभीर समस्या है 🔥🔥 &amp; <b>सच</b>",
    "জলবায়ু পরিবর্তন সত্যি ভয়ংকর 😢 www.example.com",
    "garmi bahuuuuut badh gayi hai yaar,   sarkar kuch nahi karti",
    "Ami mone kori  eta  shotti\n\nkhub   dorkar",
    "Climate change " * 200,  # long: must be truncated, not dropped
]


def training_texts(raw_comments):
    """What training feeds the tokenizer: Source A text is clean_text(raw) (scripts/merge_and_dedup.py), then
    splits.normalise_frame transforms it again before PairDataset."""
    source_a = pd.DataFrame({"id": [str(i) for i in range(len(raw_comments))],
                             "text": [clean_text(t) for t in raw_comments],
                             "label": ["None"] * len(raw_comments)})
    return normalise_frame(source_a, "youtube")["text"].tolist()


def test_model_text_is_clean_text_and_idempotent():
    for t in RAW:
        assert model_text(t) == clean_text(t)
        assert model_text(model_text(t)) == model_text(t)


def test_training_and_prediction_inputs_identical_encoder(tiny_predictor):
    train_enc = PairDataset(tiny_predictor.tok, CLAIM, training_texts(RAW), ["None"] * len(RAW), 128).enc
    pred_enc = tiny_predictor.encode(RAW)  # prediction gets the raw comment
    assert set(train_enc.keys()) == set(pred_enc.keys())
    for k in train_enc.keys():
        assert train_enc[k] == pred_enc[k]
    lengths = [len(x) for x in pred_enc["input_ids"]]
    assert max(lengths) == 128 and len(lengths) == len(RAW)  # long comment truncated, kept


def test_training_and_prediction_inputs_identical_prompt(tiny_decoder_path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tiny_decoder_path)
    tok.pad_token = tok.eos_token
    train_enc = PairDataset(tok, CLAIM, training_texts(RAW), ["None"] * len(RAW), 160, prompt=True).enc
    pred_enc = encode_raw(tok, CLAIM, RAW, 160, prompt=True)
    assert train_enc["input_ids"] == pred_enc["input_ids"]
    assert max(len(x) for x in pred_enc["input_ids"]) <= 160


def test_pair_truncation_keeps_the_claim(tiny_predictor):
    tok = tiny_predictor.tok
    enc = encode_inputs(tok, CLAIM, ["word " * 500], 64)
    claim_ids = tok(CLAIM, add_special_tokens=False)["input_ids"]
    ids = enc["input_ids"][0]
    assert len(ids) == 64
    assert ids[1:1 + len(claim_ids)] == claim_ids


@pytest.mark.parametrize("max_length", [64, 160])
def test_prompt_reserve_leaves_room_for_template(tiny_decoder_path, max_length):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tiny_decoder_path)
    enc = encode_inputs(tok, CLAIM, ["word " * 500], max_length, prompt=True)
    assert len(enc["input_ids"][0]) <= max_length
    assert PROMPT_RESERVE == 40
