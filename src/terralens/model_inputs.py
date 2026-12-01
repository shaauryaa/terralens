"""Turn comments into model inputs. Used by training (``terralens.models.encoder``) and prediction
(``terralens.inference``), so both always build identical token ids for the same comment.

Steps for one raw comment:
    1. ``terralens.preprocess.model_text`` (``clean_text``: NFC, HTML, URLs, @mentions, emoji -> :name:,
       elongation, whitespace).
    2. Encoders: the sentence pair (claim, comment), ``truncation="only_second"``, so a long comment is cut at
       ``max_length`` tokens and the claim is always kept.
       QLoRA (decoder) models: the comment is cut to ``max_length - PROMPT_RESERVE`` tokens, decoded and placed
       in ``PROMPT_TEMPLATE``; the whole prompt is then truncated at ``max_length``.
Nothing is ever dropped: a long comment is truncated, never skipped.
"""

from __future__ import annotations

from terralens.preprocess import model_text

PROMPT_TEMPLATE = ("Claim: {claim}\n"
                   "Comment: {text}\n"
                   "Stance of the comment toward the claim (Favour, Against or None):")
PROMPT_RESERVE = 40  # tokens kept free for the template around the comment


def encode_inputs(tokenizer, claim: str, texts, max_length: int, prompt: bool = False):
    """Tokenise already-transformed comments (output of ``model_text``). Returns the tokenizer's BatchEncoding."""
    texts = list(texts)
    if prompt:
        ids = [tokenizer(t, truncation=True, max_length=max_length - PROMPT_RESERVE,
                         add_special_tokens=False)["input_ids"] for t in texts]
        short = [tokenizer.decode(i) for i in ids]
        return tokenizer([PROMPT_TEMPLATE.format(claim=claim, text=t) for t in short], truncation=True,
                         max_length=max_length)
    return tokenizer([claim] * len(texts), texts, truncation="only_second", max_length=max_length)


def encode_raw(tokenizer, claim: str, raw_texts, max_length: int, prompt: bool = False):
    """``model_text`` on each raw comment, then ``encode_inputs``."""
    return encode_inputs(tokenizer, claim, [model_text(t) for t in raw_texts], max_length, prompt)
