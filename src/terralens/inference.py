"""Load saved TerraLens models for prediction.

``load_predictor(["outputs/models/e3_best_plus_bcd"])`` or ``load_predictor(["user/terralens-mmbert"])`` returns an
object with ``predict_proba(texts) -> (n, 3) array``, columns in ``terralens.LABELS`` order
(Favour, Against, None) whatever order the model's head uses (that order is read from ``model_card.json``).

Supported folders (local path or Hugging Face Hub repo id):
    encoder   full fine-tuned weights + tokenizer + model_card.json
    qlora     LoRA adapter (with its classification head) + tokenizer + model_card.json; the base model named in
              the card is loaded in 4-bit on CUDA and in fp32 (or bf16) on CPU
    ensemble  several models: pass several references, or one folder holding ``ensemble.json``:
              {"members": [{"model": "<path or repo id>", "weight": 0.6}, {"model": "...", "weight": 0.4}]}
              (relative paths are resolved against the folder of ensemble.json). Probabilities are averaged with
              the weights (equal weights when none are given).

Raw comments go in; ``terralens.model_inputs.encode_raw`` applies the training-time transform.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from terralens import LABELS
from terralens.model_card import CARD_FILE, card_offsets, read_card
from terralens.model_inputs import encode_raw
from terralens.preprocess import TEXT_TRANSFORM_VERSION

ENSEMBLE_FILE = "ensemble.json"


def resolve_device(device: str = "auto"):
    import torch

    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda requested but CUDA is not available")
    return torch.device(device)


def resolve_model_dir(ref: str | Path, base_dir: Path | None = None) -> Path:
    """Local folder, or a Hub repo id (``user/name``) downloaded with huggingface_hub."""
    p = Path(ref)
    if not p.is_absolute() and base_dir is not None and (Path(base_dir) / p).exists():
        p = Path(base_dir) / p
    if p.exists():
        if not p.is_dir():
            raise ValueError(f"--model {ref}: expected a folder, got a file")
        return p
    s = str(ref)
    if s.count("/") == 1 and "\\" not in s and not s.startswith((".", "/")):
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(repo_id=s))
    raise ValueError(f"--model {ref}: no such local folder, and not a Hub repo id of the form user/name")


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


class TransformersPredictor:
    """One saved model (encoder or QLoRA adapter)."""

    def __init__(self, model_dir: Path, device: str = "auto", batch_size: int = 32, apply_offsets: bool = False,
                 cpu_dtype: str = "float32"):
        import torch
        from transformers import AutoTokenizer

        self.model_dir = Path(model_dir)
        self.card = card = read_card(self.model_dir)
        if card["text_transform"] != TEXT_TRANSFORM_VERSION:
            raise ValueError(f"{self.model_dir}: trained with text transform {card['text_transform']!r}, this code "
                             f"applies {TEXT_TRANSFORM_VERSION!r}; predictions would not match training")
        self.name = card.get("exp_id") or self.model_dir.name
        self.device = resolve_device(device)
        self.batch_size = int(batch_size)
        self.claim, self.max_length = card["claim"], int(card["max_length"])
        self.prompt = card.get("input_format", "pair") == "prompt"
        self.head_labels = list(card["labels"])
        self.offsets = card_offsets(card)
        if self.offsets is not None:
            warnings.warn(f"{self.name}: model_card.json has non-zero logit offsets {card['offsets']}; "
                          + ("they ARE applied (--apply-offsets)." if apply_offsets else
                             "they are NOT applied (default; pass --apply-offsets to use them)."), stacklevel=2)
        self.apply_offsets = bool(apply_offsets and self.offsets is not None)
        self.tok = AutoTokenizer.from_pretrained(self.model_dir)
        if card["model_type"] == "qlora":
            self.model = self._load_qlora(torch, cpu_dtype)
        else:
            from transformers import AutoModelForSequenceClassification

            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
            self.model.to(self.device)
        self.model.eval()
        self._check_head()
        self.fp16 = self.device.type == "cuda"

    def _load_qlora(self, torch, cpu_dtype: str):
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification

        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "right"
        labels = self.head_labels
        kwargs = {"num_labels": len(labels), "id2label": dict(enumerate(labels)),
                  "label2id": {lab: i for i, lab in enumerate(labels)}}
        if self.device.type == "cuda":
            from transformers import BitsAndBytesConfig

            kwargs.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                                 bnb_4bit_compute_dtype=torch.float16,
                                                                 bnb_4bit_use_double_quant=True),
                          device_map={"": 0}, dtype=torch.float16)
        else:
            kwargs["dtype"] = {"float32": torch.float32, "bfloat16": torch.bfloat16}[cpu_dtype]
        base = AutoModelForSequenceClassification.from_pretrained(self.card["base_model"], **kwargs)
        base.config.pad_token_id = self.tok.pad_token_id
        model = PeftModel.from_pretrained(base, self.model_dir)
        if self.device.type != "cuda":
            model.to(self.device)
        return model

    def _check_head(self) -> None:
        cfg = self.model.config
        if int(cfg.num_labels) != len(LABELS):
            raise ValueError(f"{self.name}: model head has {cfg.num_labels} outputs, expected {len(LABELS)}")
        id2label = {int(k): v for k, v in (getattr(cfg, "id2label", None) or {}).items()}
        named = [id2label.get(i) for i in range(len(LABELS))]
        if set(named) == set(LABELS) and named != self.head_labels:
            raise ValueError(f"{self.name}: config.json id2label {named} disagrees with model_card.json labels "
                             f"{self.head_labels}")

    def encode(self, texts):
        """Token ids for raw comments, exactly as in training (``model_inputs.encode_raw``)."""
        return encode_raw(self.tok, self.claim, texts, self.max_length, self.prompt)

    def logits(self, texts, progress=None) -> np.ndarray:
        """Raw logits in the head's label order, rows in input order.

        ``progress(rows_done, rows_total)`` is called after each batch; it does not change the batching, so the
        logits are the same with or without it.
        """
        import torch
        from transformers import DataCollatorWithPadding

        texts = list(texts)
        out = np.zeros((len(texts), len(LABELS)), dtype=np.float32)
        if not texts:
            return out
        enc = self.encode(texts)
        items = [{k: enc[k][i] for k in enc.keys()} for i in range(len(texts))]
        order = np.argsort([len(it["input_ids"]) for it in items], kind="stable")  # similar lengths per batch
        collate = DataCollatorWithPadding(self.tok)
        with torch.no_grad():
            for start in range(0, len(order), self.batch_size):
                idx = order[start:start + self.batch_size]
                batch = {k: v.to(self.device) for k, v in collate([items[i] for i in idx]).items()}
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.fp16):
                    logits = self.model(**batch).logits
                out[idx] = logits.float().cpu().numpy()
                if progress is not None:
                    progress(min(start + self.batch_size, len(order)), len(order))
        return out

    def predict_proba(self, texts, progress=None) -> np.ndarray:
        """Probabilities, columns in ``terralens.LABELS`` order (``progress`` as in ``logits``)."""
        z = self.logits(texts, progress=progress)
        if self.apply_offsets:
            z = z + np.asarray(self.offsets, dtype=np.float32)
        p = softmax(z)
        return p[:, [self.head_labels.index(lab) for lab in LABELS]]


class EnsemblePredictor:
    """Weighted average of members' probabilities (all in ``terralens.LABELS`` order)."""

    def __init__(self, members: list, weights: list[float] | None = None):
        if not members:
            raise ValueError("ensemble has no members")
        w = np.ones(len(members)) if weights is None else np.asarray(weights, dtype=float)
        if len(w) != len(members) or (w < 0).any() or w.sum() <= 0:
            raise ValueError(f"ensemble weights {list(w)} do not fit {len(members)} members")
        self.members, self.weights = members, w / w.sum()
        self.name = "ensemble(" + ", ".join(m.name for m in members) + ")"

    def predict_proba(self, texts, progress=None) -> np.ndarray:
        """Weighted mean; ``progress(rows_done, rows_total)`` counts every member's rows (total = members x rows)."""
        texts = list(texts)
        n, k = len(texts), len(self.members)
        total = None
        for j, (m, w) in enumerate(zip(self.members, self.weights)):
            hook = None if progress is None else (lambda d, _t, j=j: progress(j * n + d, k * n))
            p = w * call_predict_proba(m, texts, hook)
            total = p if total is None else total + p
        return total


def call_predict_proba(predictor, texts, progress=None) -> np.ndarray:
    """``predictor.predict_proba(texts)``, passing ``progress`` only to predictors that accept it."""
    if progress is None:
        return predictor.predict_proba(texts)
    import inspect

    try:
        accepts = "progress" in inspect.signature(predictor.predict_proba).parameters
    except (TypeError, ValueError):
        accepts = False
    if accepts:
        return predictor.predict_proba(texts, progress=progress)
    out = predictor.predict_proba(texts)
    progress(len(texts), len(texts))
    return out


def _load_one(ref, base_dir=None, **kw):
    d = resolve_model_dir(ref, base_dir)
    if not (d / CARD_FILE).exists() and (d / ENSEMBLE_FILE).exists():
        spec = json.loads((d / ENSEMBLE_FILE).read_text(encoding="utf-8"))
        members = spec.get("members") or []
        refs = [m["model"] if isinstance(m, dict) else m for m in members]
        weights = [float(m.get("weight", 1.0)) if isinstance(m, dict) else 1.0 for m in members]
        return EnsemblePredictor([_load_one(r, d, **kw) for r in refs], weights)
    return TransformersPredictor(d, **kw)


def load_predictor(refs, device: str = "auto", batch_size: int = 32, apply_offsets: bool = False,
                   weights: list[float] | None = None, cpu_dtype: str = "float32"):
    """One reference -> that model (or the ensemble its ensemble.json describes); several -> an ensemble."""
    refs = [refs] if isinstance(refs, (str, Path)) else list(refs)
    kw = {"device": device, "batch_size": batch_size, "apply_offsets": apply_offsets, "cpu_dtype": cpu_dtype}
    models = [_load_one(r, **kw) for r in refs]
    if len(models) == 1 and weights is None:
        return models[0]
    return EnsemblePredictor(models, weights)


def predict_labels_from_proba(proba: np.ndarray) -> list[str]:
    """Arg-max label per row (ties go to the first label in LABELS order)."""
    return [LABELS[i] for i in np.asarray(proba).argmax(axis=1)]
