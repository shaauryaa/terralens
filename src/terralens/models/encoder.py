"""Fine-tune a multilingual encoder (or a QLoRA decoder) as a (claim, comment) stance classifier (E2 / E3 / E4, CV).

Training: class-weighted cross-entropy (weights = n / (3 * count), from every training row or, with
``class_weights_from: youtube``, from the Source A rows only), optional per-row weights for non-YouTube rows
(``extra_weight``), AdamW, linear warm-up then decay, fp16 autocast on CUDA, gradient accumulation, early stopping on
validation Macro F1 (the best evaluation point's weights are kept). Evaluation every ``eval_every`` epochs (1.0, or
0.5 for QLoRA). Each evaluation logs train loss, validation loss (same class-weighted criterion), validation Macro F1
and Against F1. With ``two_stage_epochs: N`` the model is first trained N epochs on the extra data only, then on
Source A only. Data recipes (which extra rows are used) are config keys, see ``terralens.recipes``.
Distillation (optional): ``distill_from: <csv>`` (id, prob_Favour, prob_Against, prob_None, e.g. the prompted LLM's
out-of-fold probabilities) and ``distill_alpha`` (default 0.5): rows with a teacher row are trained with
alpha * class-weighted CE(gold) + (1 - alpha) * soft CE(0.9 * teacher + 0.1 / 3); rows without one (extra data B/C/D)
keep the normal loss (``distill_ce``).

Modes
    default         fixed split: train on the train split (+ extra data), early stopping on val, score val and test.
                    Per-class logit offsets are tuned on val only and test is reported with and without them.
    --fold K        5-fold CV on the train + val pool (data/splits/cv_folds.csv): train on the other four folds
                    (+ extra data), early stopping on fold K, save fold K's out-of-fold predictions with
                    probabilities. The test split is never loaded or scored.
    final fit       ``train_final`` (scripts/final_fit.py): fixed epochs, no early stopping.

Outputs
    results/<exp_id>.json                        default mode: config, seed, history, metrics
    results/predictions/<exp_id>_{val,test}.csv  default mode: ids, gold, predictions, logits (no comment text)
    results/cv/<exp_id>_fold<K>.json             --fold: history, best epoch, loss gap, fold metrics, data counts
    results/predictions/cv/<exp_id>_fold<K>.csv  --fold: id, video_id, fold, gold, pred, prob_<label> (no text)
    <save_model_dir>/<exp_id>/                   with --save-model-dir: weights (QLoRA: LoRA adapter + head),
                                                 tokenizer, model_card.json, Hub README.md (terralens.model_card)
    With --limit everything goes to outputs/dryrun/ instead of results/.

Usage:
    python -m terralens.models.encoder --config configs/e2_xlmr.yaml
    python -m terralens.models.encoder --config configs/e2_xlmr.yaml --seed 43        # exp_id gets _s43
    python -m terralens.models.encoder --config configs/e2_mmbert.yaml --exp-suffix _robust \\
        --extra-eval challenge=data/challenge/challenge.csv test_noisy=data/processed/test_noisy.csv
    python -m terralens.models.encoder --config configs/cv_mmbert_r1.yaml --fold 0
    python -m terralens.models.encoder --config configs/cv_qlora.yaml --recipe-from configs/cv_mmbert_r1.yaml --fold 0
    python -m terralens.models.encoder --config configs/cv_mmbert_r0.yaml --fold 0 --limit 32 \\
        --model hf-internal-testing/tiny-random-bert                                     # CPU dry run
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from terralens import CLAIM, LABEL2ID, LABELS
from terralens.model_card import save_model_with_card
from terralens.model_inputs import PROMPT_TEMPLATE, encode_inputs  # noqa: F401  (PROMPT_TEMPLATE re-exported)
from terralens.reporting import ROOT, environment, split_metrics, write_predictions, write_result
from terralens.splits import load_splits, normalise_frame
from terralens.thresholds import predict_labels, tune_offsets

DEFAULTS = {
    "claim": CLAIM,
    "max_length": 128,
    "lr": 2e-5,
    "batch_size": 32,
    "grad_accum": 1,
    "epochs": 4,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
    "fp16": True,
    "class_weighted": True,
    "early_stopping_patience": 2,
    "eval_every": 1.0,
    "seed": 42,
    "extra_train": [],
    "class_weights_from": "all",
    "two_stage_epochs": 0,
    "near_dup_check": True,
    "eval_batch_size": 64,
    "n_boot": 1000,
    "extra_eval": {},
    "final_extra_eval": {"challenge": "data/challenge/challenge.csv", "test_noisy": "data/processed/test_noisy.csv"},
    "exp_suffix": "",
}


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    cfg = dict(DEFAULTS)
    cfg.update(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    cfg.update({k: v for k, v in (overrides or {}).items() if v is not None})
    if "exp_id" not in cfg or "model_name" not in cfg:
        raise ValueError(f"{path}: exp_id and model_name are required")
    return cfg


def resolve_exp_id(cfg: dict) -> str:
    """exp_id with ``{recipe}`` filled in (configs shared by several recipes, e.g. cv_qlora_{recipe})."""
    return str(cfg["exp_id"]).format(recipe=cfg.get("recipe", "r0"))


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights(labels) -> np.ndarray:
    counts = np.array([max(1, sum(1 for y in labels if y == lab)) for lab in LABELS], dtype=float)
    return counts.sum() / (len(LABELS) * counts)


class PairDataset:
    """(claim, comment) sentence pairs for encoders; ``prompt=True`` gives one prompt string (decoder models).

    ``texts`` are already transformed by ``splits.normalise_frame`` (``preprocess.model_text``); the encoding is
    ``model_inputs.encode_inputs``, the same function prediction uses. ``weights``: optional per-row loss weights.
    """

    def __init__(self, tokenizer, claim: str, texts, labels, max_length: int, prompt: bool = False, weights=None,
                 teacher=None):
        self.enc = encode_inputs(tokenizer, claim, texts, max_length, prompt)
        self.labels = [LABEL2ID[y] for y in labels]
        self.weights = None if weights is None else [float(w) for w in weights]
        self.teacher = None if teacher is None else [list(map(float, t)) for t in np.asarray(teacher, dtype=float)]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        if self.weights is not None:
            item["sample_weight"] = self.weights[i]
        if self.teacher is not None:
            item["teacher"] = self.teacher[i]
        return item


def make_collate(tok):
    """DataCollatorWithPadding that carries an optional float ``sample_weight`` and ``teacher`` row (3 probabilities,
    NaN when the row has no teacher) per row."""
    import torch
    from transformers import DataCollatorWithPadding

    base = DataCollatorWithPadding(tok)

    def collate(items):
        w = [it.pop("sample_weight") for it in items] if items and "sample_weight" in items[0] else None
        t = [it.pop("teacher") for it in items] if items and "teacher" in items[0] else None
        batch = base(items)
        if w is not None:
            batch["sample_weight"] = torch.tensor(w, dtype=torch.float32)
        if t is not None:
            batch["teacher"] = torch.tensor(t, dtype=torch.float32)
        return batch

    return collate


def predict_logits(model, loader, device, fp16: bool) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items() if k not in ("labels", "sample_weight", "teacher")}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=fp16):
                logits = model(**batch).logits
            out.append(logits.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(LABELS)))


def weighted_ce(logits, labels, class_w, sample_w=None):
    """Class-weighted cross-entropy with optional per-row weights: sum(s * c[y] * nll) / sum(s * c[y]).

    With every row weight 1 this equals torch's CrossEntropyLoss(weight=c) (mean reduction)."""
    import torch.nn.functional as F

    ce = F.cross_entropy(logits, labels, weight=class_w, reduction="none")
    cw = class_w[labels]
    if sample_w is None:
        return ce.sum() / cw.sum()
    return (sample_w * ce).sum() / (sample_w * cw).sum()


TEACHER_SMOOTHING = 0.1  # teacher probabilities used as 0.9 * teacher + 0.1 / 3


def load_teacher(path) -> dict:
    """{comment id: teacher probabilities in LABELS order} from a CSV with columns id, prob_Favour, prob_Against,
    prob_None (e.g. the prompted LLM's out-of-fold predictions, scripts/make_teacher_probs.py). Rows are
    renormalised to sum 1; duplicated ids or rows without probability mass are errors."""
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    df = pd.read_csv(p, dtype={"id": str}, keep_default_na=False)
    cols = [f"prob_{lab}" for lab in LABELS]
    missing = [c for c in ["id", *cols] if c not in df.columns]
    if missing:
        raise ValueError(f"{p}: missing columns {missing}")
    if df["id"].duplicated().any():
        raise ValueError(f"{p}: duplicated ids, e.g. {df.loc[df['id'].duplicated(), 'id'].iloc[0]!r}")
    probs = df[cols].astype(float).to_numpy()
    s = probs.sum(axis=1)
    if (s <= 0).any() or np.isnan(s).any():
        raise ValueError(f"{p}: rows without valid probabilities")
    probs = probs / s[:, None]
    return dict(zip(df["id"], probs))


def teacher_matrix(ids, teacher: dict, smoothing: float = TEACHER_SMOOTHING) -> np.ndarray:
    """(n, 3) smoothed teacher probabilities for ``ids``; rows whose id has no teacher are NaN (normal loss)."""
    k = len(LABELS)
    out = np.full((len(ids), k), np.nan)
    for i, cid in enumerate(map(str, ids)):
        t = teacher.get(cid)
        if t is not None:
            out[i] = (1.0 - smoothing) * np.asarray(t, dtype=float) + smoothing / k
    return out


def distill_ce(logits, labels, class_w, teacher, alpha: float, sample_w=None):
    """Class-weighted CE on gold labels mixed with soft CE on teacher probabilities, per row:
    rows with a teacher: alpha * c[y] * nll(y) + (1 - alpha) * (-sum_k t_k log p_k); rows without (teacher NaN): the
    normal c[y] * nll(y). The batch loss divides by sum(s * (a * c[y] + 1 - a)) with a = alpha (teacher rows) or 1,
    so a batch without teacher rows gives exactly ``weighted_ce``."""
    import torch
    import torch.nn.functional as F

    logp = F.log_softmax(logits, dim=-1)
    nll = -logp.gather(1, labels[:, None]).squeeze(1)
    has = ~torch.isnan(teacher).any(dim=1)
    t = torch.nan_to_num(teacher, nan=0.0)
    soft = -(t * logp).sum(dim=1)
    a = torch.where(has, torch.full_like(nll, float(alpha)), torch.ones_like(nll))
    cw = class_w[labels]
    s = torch.ones_like(nll) if sample_w is None else sample_w
    return (s * (a * cw * nll + (1 - a) * soft)).sum() / (s * (a * cw + (1 - a))).sum()


def loss_from_logits(logits: np.ndarray, gold, class_w) -> float:
    """The training criterion (class-weighted CE, no row weights) on held-out logits."""
    if len(gold) == 0:
        return float("nan")
    z = np.asarray(logits, dtype=float)
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    y = np.array([LABEL2ID[g] for g in gold])
    cw = np.asarray(class_w, dtype=float)[y]
    return float((cw * -logp[np.arange(len(y)), y]).sum() / cw.sum())


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def load_qlora_model(cfg: dict, tok, device):
    """4-bit base model with a LoRA sequence-classification head (QLoRA, PEFT). CUDA only for 4-bit."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig

    q = cfg["qlora"]
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    kwargs = {"num_labels": len(LABELS), "id2label": dict(enumerate(LABELS)), "label2id": LABEL2ID}
    if device.type == "cuda":
        kwargs.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                             bnb_4bit_compute_dtype=torch.float16,
                                                             bnb_4bit_use_double_quant=True),
                      device_map={"": 0}, dtype=torch.float16)
    model = AutoModelForSequenceClassification.from_pretrained(cfg["model_name"], **kwargs)
    model.config.pad_token_id = tok.pad_token_id
    if device.type == "cuda":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=q.get("gradient_checkpointing", True))
    lora = LoraConfig(task_type="SEQ_CLS", r=q.get("r", 16), lora_alpha=q.get("alpha", 32),
                      lora_dropout=q.get("dropout", 0.05),
                      target_modules=q.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                                              "up_proj", "down_proj"]))
    model = get_peft_model(model, lora)
    for n, p in model.named_parameters():  # the classification head is trained in fp32
        if "score" in n and p.requires_grad:
            p.data = p.data.float()
    if device.type != "cuda":
        model.to(device)
    model.print_trainable_parameters()
    return model


class Runner:
    """Model, tokenizer and device for one run, plus the shared training loop."""

    def __init__(self, cfg: dict):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fp16 = bool(cfg["fp16"]) and self.device.type == "cuda"
        self.tok = AutoTokenizer.from_pretrained(cfg["model_name"])
        self.qlora = bool(cfg.get("qlora"))
        if self.qlora:
            self.model = load_qlora_model(cfg, self.tok, self.device)
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                cfg["model_name"], num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID,
                ignore_mismatched_sizes=True)
            self.model.to(self.device)
        self.collate = make_collate(self.tok)

    def dataset(self, df: pd.DataFrame, weights=None, teacher=None) -> PairDataset:
        return PairDataset(self.tok, self.cfg["claim"], df["text"].tolist(), df["label"].tolist(),
                           self.cfg["max_length"], prompt=self.qlora, weights=weights, teacher=teacher)

    def eval_loader(self, df: pd.DataFrame):
        from torch.utils.data import DataLoader

        return DataLoader(self.dataset(df), batch_size=self.cfg["eval_batch_size"], collate_fn=self.collate)

    def logits(self, df: pd.DataFrame) -> np.ndarray:
        return predict_logits(self.model, self.eval_loader(df), self.device, self.fp16)

    def fit(self, train: pd.DataFrame, class_w, sample_w=None, val: pd.DataFrame | None = None,
            epochs: float | None = None, schedule_epochs: float | None = None, early_stop: bool = True,
            stage: str = "main", results_dir: Path | None = None, teacher=None, alpha: float = 0.5) -> dict:
        """Train on ``train``. With ``val``: evaluate every ``eval_every`` epochs, keep the best weights (early
        stopping with ``early_stopping_patience`` evaluation points when ``early_stop``). ``epochs`` may be
        fractional (final fit); the LR schedule spans ``schedule_epochs`` (default ``epochs``), so a final fit can
        follow the CV schedule and stop at the CV median best epoch. ``teacher``: optional (n, 3) teacher
        probabilities per training row (NaN = no teacher), trained with ``distill_ce`` and ``alpha``; validation
        loss stays the gold-label criterion. Returns {"history", "best_epoch"}."""
        import torch
        from torch.utils.data import DataLoader
        from transformers import get_linear_schedule_with_warmup

        cfg, model, device, fp16 = self.cfg, self.model, self.device, self.fp16
        epochs = float(cfg["epochs"] if epochs is None else epochs)
        schedule_epochs = float(schedule_epochs or epochs)
        g = torch.Generator()
        g.manual_seed(cfg["seed"])
        loader = DataLoader(self.dataset(train, sample_w, teacher), batch_size=cfg["batch_size"], shuffle=True,
                            collate_fn=self.collate, generator=g)
        n_batches = len(loader)
        max_batches = max(1, int(round(epochs * n_batches)))
        val_loader = self.eval_loader(val) if val is not None else None
        cw_t = torch.tensor(np.asarray(class_w, dtype=np.float32), device=device)
        no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight")
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        params = [
            {"params": [p for n, p in trainable if not any(nd in n for nd in no_decay)],
             "weight_decay": cfg["weight_decay"]},
            {"params": [p for n, p in trainable if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
        ]
        opt = torch.optim.AdamW(params, lr=float(cfg["lr"]))
        total = max(1, math.ceil(math.ceil(schedule_epochs * n_batches) / cfg["grad_accum"]))
        sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * total), total)
        scaler = torch.amp.GradScaler("cuda", enabled=fp16)
        per_eval = max(1, math.ceil(n_batches * float(cfg.get("eval_every", 1.0))))
        patience = int(cfg["early_stopping_patience"])
        from terralens.evaluate import against_f1, macro_f1

        history, best, best_state, best_epoch, bad = [], -1.0, None, None, 0
        done, running, n_run, t_seg = 0, 0.0, 0, time.time()
        budget = cfg.get("time_budget_minutes")
        stop = False
        for epoch in range(1, math.ceil(max_batches / n_batches) + 1):
            model.train()
            opt.zero_grad()
            for step, batch in enumerate(loader, 1):
                labels = batch.pop("labels").to(device)
                sw = batch.pop("sample_weight", None)
                sw = sw.to(device) if sw is not None else None
                tt = batch.pop("teacher", None)
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=fp16):
                    logits = model(**batch).logits
                if tt is None:
                    loss = weighted_ce(logits.float(), labels, cw_t, sw) / cfg["grad_accum"]
                else:
                    loss = distill_ce(logits.float(), labels, cw_t, tt.to(device), alpha, sw) / cfg["grad_accum"]
                scaler.scale(loss).backward()
                done += 1
                last = step == n_batches or done == max_batches
                if step % cfg["grad_accum"] == 0 or last:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                    opt.zero_grad()
                running += loss.item() * cfg["grad_accum"]
                n_run += 1
                if budget and epoch == 1 and step == 20 and stage == "main":
                    per_step = (time.time() - t_seg) / 20
                    projected = per_step * n_batches * epochs / 60
                    fit = int(budget * 60 // (per_step * n_batches * 1.15))  # 15% for evaluation
                    print(f"  projected training time {projected:.0f} min for {epochs:g} epochs "
                          f"(budget {budget} min)", flush=True)
                    if fit < 1:
                        write_result(resolve_exp_id(cfg) + cfg.get("exp_suffix", ""), {
                            "kind": "skipped", "config": {k: v for k, v in cfg.items() if k != "exp_id"},
                            "seed": cfg["seed"], "reason": f"projected {projected:.0f} min > budget {budget} min"},
                            Path(results_dir) if results_dir else ROOT / "results")
                        raise SystemExit(f"skipped: one epoch alone would exceed the {budget} min budget")
                    if fit < epochs:
                        print(f"  reducing epochs {epochs:g} -> {fit} to fit the budget", flush=True)
                        epochs, max_batches = float(fit), fit * n_batches
                        cfg["epochs"] = fit  # recorded in the result file, as before
                at_eval = step % per_eval == 0 or step == n_batches or done == max_batches
                if at_eval:
                    point = round(epoch - 1 + step / n_batches, 2)
                    train_time = time.time() - t_seg
                    h = {"epoch": point, "stage": stage, "train_loss": round(running / max(1, n_run), 4),
                         "epoch_seconds": round(train_time, 1)}
                    if val_loader is not None:
                        t1 = time.time()
                        vl = predict_logits(model, val_loader, device, fp16)
                        vp = predict_labels(vl)
                        vf, va = macro_f1(val["label"], vp), against_f1(val["label"], vp)
                        h.update({"val_loss": round(loss_from_logits(vl, val["label"].tolist(), class_w), 4),
                                  "val_macro_f1": round(vf, 4), "val_against_f1": round(va, 4),
                                  "eval_seconds": round(time.time() - t1, 1)})
                        model.train()
                    history.append(h)
                    print(f"  [{stage}] epoch {point:g}: train_loss={h['train_loss']}"
                          + (f" val_loss={h['val_loss']} val macroF1={h['val_macro_f1']:.4f} "
                             f"againstF1={h['val_against_f1']:.4f}" if val_loader is not None else "")
                          + f" time={train_time:.0f}s", flush=True)
                    running, n_run, t_seg = 0.0, 0, time.time()
                    if val_loader is not None and early_stop:
                        if h["val_macro_f1"] > best + 1e-9:
                            best, bad, best_epoch = h["val_macro_f1"], 0, point
                            keep = {n for n, _ in trainable} if self.qlora else None
                            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()
                                          if keep is None or k in keep}  # QLoRA: only the trained LoRA / head
                        else:
                            bad += 1
                            if bad >= patience:
                                print(f"  early stop after epoch {point:g}", flush=True)
                                stop = True
                if done >= max_batches or stop:
                    stop = True
                    break
            if stop:
                break
        if best_state is not None:
            model.load_state_dict(best_state, strict=not self.qlora)
        if best_epoch is None and history:
            best_epoch = history[-1]["epoch"]
        return {"history": history, "best_epoch": best_epoch}

    def train_recipe(self, data: dict, val: pd.DataFrame | None, epochs=None, schedule_epochs=None,
                     early_stop: bool = True, results_dir: Path | None = None) -> dict:
        """Stage 1 (two-stage recipes: extra rows only), then the main stage. Returns history, best epoch and the
        class weights of the main stage."""
        from terralens.recipes import class_weight_labels, sample_weights

        cfg = self.cfg
        history = []
        stage1 = data.get("stage1")
        if stage1 is not None and len(stage1) and int(cfg.get("two_stage_epochs") or 0) > 0:
            cw1 = class_weights(class_weight_labels(stage1, {"class_weights_from": "all"})) \
                if cfg["class_weighted"] else np.ones(len(LABELS))
            r1 = self.fit(stage1, cw1, sample_weights(stage1, cfg.get("extra_weight")), val=val,
                          epochs=cfg["two_stage_epochs"], early_stop=False, stage="stage1", results_dir=results_dir)
            history += r1["history"]
        train = data["train"]
        cw = class_weights(class_weight_labels(train, cfg)) if cfg["class_weighted"] else np.ones(len(LABELS))
        sw = sample_weights(train, cfg.get("extra_weight")) if cfg.get("extra_weight") is not None else None
        teacher, distill, alpha = None, None, float(cfg.get("distill_alpha", 0.5))
        if cfg.get("distill_from"):
            teacher = teacher_matrix(train["id"].tolist(), load_teacher(cfg["distill_from"]))
            n_t = int((~np.isnan(teacher).any(axis=1)).sum())
            distill = {"from": str(cfg["distill_from"]), "alpha": alpha, "smoothing": TEACHER_SMOOTHING,
                       "train_rows_with_teacher": n_t, "train_rows_without_teacher": len(train) - n_t}
            print(f"  distillation: {n_t} of {len(train)} training rows have a teacher (alpha {alpha:g})", flush=True)
        r = self.fit(train, cw, sw, val=val, epochs=epochs, schedule_epochs=schedule_epochs, early_stop=early_stop,
                     results_dir=results_dir, teacher=teacher, alpha=alpha)
        return {"history": history + r["history"], "best_epoch": r["best_epoch"], "class_weights": cw,
                "distill": distill}


def _sample(df: pd.DataFrame | None, limit: int | None):
    if df is None or not limit:
        return df
    return df.sample(min(limit, len(df)), random_state=42).reset_index(drop=True)


def data_summary(data: dict) -> dict:
    train = data["train"]
    return {"train": len(train),
            "train_by_source": {str(k): int(v) for k, v in train["source"].value_counts().items()},
            "train_label": {lab: int((train["label"] == lab).sum()) for lab in LABELS},
            "stage1": len(data["stage1"]) if data.get("stage1") is not None else 0,
            "recipe_report": data.get("report")}


def best_point(history: list[dict], best_epoch) -> dict:
    """Train / validation loss at the best evaluation point of the main stage, and their gap (val - train)."""
    for h in history:
        if h.get("stage", "main") == "main" and h["epoch"] == best_epoch and "val_loss" in h:
            return {"epoch": best_epoch, "train_loss": h["train_loss"], "val_loss": h["val_loss"],
                    "loss_gap": round(h["val_loss"] - h["train_loss"], 4), "val_macro_f1": h["val_macro_f1"]}
    return {"epoch": best_epoch}


def recipe_meta(cfg: dict) -> dict:
    from terralens.recipes import RECIPE_KEYS

    return {k: cfg.get(k) for k in RECIPE_KEYS if k in cfg}


# ============================================================================================ default (fixed split)


def train_and_evaluate(cfg: dict, limit: int | None = None, results_dir: Path | None = None,
                       pred_dir: Path | None = None) -> dict:
    from terralens.recipes import build_training_data

    set_seed(cfg["seed"])
    splits = load_splits(limit=None)
    val, test = splits["val"], splits["test"]
    data = build_training_data(cfg, splits["train"], {"val": val, "test": test}, near_dup=cfg["near_dup_check"])
    data["train"], data["stage1"] = _sample(data["train"], limit), _sample(data["stage1"], limit)
    val, test = _sample(val, limit), _sample(test, limit)
    train = data["train"]
    run = Runner(cfg)
    print(f"[{resolve_exp_id(cfg)}] model={cfg['model_name']} device={run.device} fp16={run.fp16} "
          f"train={len(train)} stage1={len(data['stage1'])} val={len(val)} test={len(test)}", flush=True)
    res = run.train_recipe(data, val, results_dir=results_dir)
    weights = res["class_weights"]

    val_logits, test_logits = run.logits(val), run.logits(test)
    offsets, val_tuned_f1 = tune_offsets(val_logits, val["label"])
    val_pred, test_pred = predict_labels(val_logits), predict_labels(test_logits)
    val_pred_t, test_pred_t = predict_labels(val_logits, offsets), predict_labels(test_logits, offsets)
    nb, seed = cfg["n_boot"], cfg["seed"]
    exp_id = (resolve_exp_id(cfg) + (f"_s{seed}" if seed != 42 else "") + cfg.get("exp_suffix", "")
              + (f"_dryrun{limit}" if limit else ""))
    history = res["history"]
    payload = {
        "kind": "qlora" if run.qlora else "encoder",
        "config": {k: v for k, v in cfg.items() if k != "exp_id"},
        "seed": seed,
        "dry_run_limit": limit,
        "environment": environment(),
        "data": {**data_summary(data), "val": len(val), "test": len(test),
                 "class_weights": [round(float(w), 4) for w in weights]},
        "history": history,
        "best_epoch": res["best_epoch"],
        "seconds_per_epoch_mean": round(float(np.mean([h["epoch_seconds"] for h in history])), 1) if history else None,
        "selection": "best epoch by val Macro F1; offsets tuned on val Macro F1",
        "val": split_metrics(val, val_pred, nb, seed),
        "test": split_metrics(test, test_pred, nb, seed),
        "thresholds": {
            "offsets": dict(zip(LABELS, offsets)),
            "val_macro_f1_tuned": val_tuned_f1,
            "note": "offsets added to logits, tuned on val only; val_tuned is optimistic (tuned on itself)",
            "val_tuned": split_metrics(val, val_pred_t, nb, seed),
            "test_tuned": split_metrics(test, test_pred_t, nb, seed),
        },
    }
    rd = Path(results_dir) if results_dir else (ROOT / "outputs" / "dryrun" if limit else ROOT / "results")
    pdir = Path(pred_dir) if pred_dir else rd / "predictions"
    # Extra evaluation-only sets (challenge set, noisy test copy): reported, never used for any choice.
    for name, rel in (cfg.get("extra_eval") or {}).items():
        path_e = ROOT / rel
        if not path_e.exists():
            print(f"  extra eval {name}: {rel} not found, skipped", flush=True)
            continue
        df_e = normalise_frame(pd.read_csv(path_e, dtype=str, keep_default_na=False))
        if limit:
            df_e = df_e.head(limit)
        logits_e = run.logits(df_e)
        pred_e, pred_e_t = predict_labels(logits_e), predict_labels(logits_e, offsets)
        payload.setdefault("extra_eval", {})[name] = {"source": rel, "plain": split_metrics(df_e, pred_e, nb, seed),
                                                      "tuned": split_metrics(df_e, pred_e_t, nb, seed)}
        write_predictions(exp_id, name, df_e, pred_e, logits_e, pdir, {"pred_tuned": pred_e_t})
        print(f"  extra eval {name}: n={len(df_e)} macroF1={payload['extra_eval'][name]['plain']['macro_f1']}", flush=True)
    path = write_result(exp_id, payload, rd)
    write_predictions(exp_id, "val", val, val_pred, val_logits, pdir, {"pred_tuned": val_pred_t})
    write_predictions(exp_id, "test", test, test_pred, test_logits, pdir, {"pred_tuned": test_pred_t})
    print(f"[{exp_id}] val macroF1={payload['val']['macro_f1']} test macroF1={payload['test']['macro_f1']} "
          f"test(tuned)={payload['thresholds']['test_tuned']['macro_f1']} -> {path}", flush=True)
    if cfg.get("save_model_dir"):
        out = save_model_with_card(run.model, run.tok, Path(cfg["save_model_dir"]) / exp_id, cfg, exp_id, payload,
                                   result_path=path)
        print(f"[{exp_id}] saved model, tokenizer and model_card.json -> {out}", flush=True)
    return payload


# ============================================================================================ cross-validation


def train_fold(cfg: dict, fold: int, cv_path, limit: int | None = None, results_dir: Path | None = None,
               pred_dir: Path | None = None) -> dict:
    """Train on the other folds (+ extra data), early-stop on fold ``fold``, write its OOF predictions."""
    from terralens.cv import load_cv_pool
    from terralens.evaluate import metrics_json
    from terralens.recipes import build_training_data

    set_seed(cfg["seed"])
    t0 = time.time()
    pool = load_cv_pool(cv_path)
    n_folds = int(pool["fold"].max()) + 1
    if not 0 <= fold < n_folds:
        raise ValueError(f"--fold {fold}: folds are 0..{n_folds - 1}")
    val = pool[pool["fold"] == fold].drop(columns="fold").reset_index(drop=True)
    a_train = pool[pool["fold"] != fold].drop(columns="fold").reset_index(drop=True)
    data = build_training_data(cfg, a_train, {"val_fold": val}, near_dup=cfg["near_dup_check"])
    data["train"], data["stage1"] = _sample(data["train"], limit), _sample(data["stage1"], limit)
    val = _sample(val, limit)
    exp_id = resolve_exp_id(cfg) + (f"_s{cfg['seed']}" if cfg["seed"] != 42 else "") + cfg.get("exp_suffix", "")
    run = Runner(cfg)
    print(f"[{exp_id} fold {fold}] model={cfg['model_name']} device={run.device} fp16={run.fp16} "
          f"train={len(data['train'])} stage1={len(data['stage1'])} val={len(val)}", flush=True)
    res = run.train_recipe(data, val, results_dir=results_dir)
    logits = run.logits(val)
    proba = softmax(logits)
    pred = predict_labels(logits)
    rd = Path(results_dir) if results_dir else (ROOT / "outputs" / "dryrun" if limit else ROOT / "results")
    pdir = Path(pred_dir) if pred_dir else rd / "predictions"
    from terralens.cv import write_oof

    oof_path = write_oof(pdir / "cv" / f"{exp_id}_fold{fold}.csv", val, fold, pred, proba)
    payload = {
        "kind": "cv_fold", "model_kind": "qlora" if run.qlora else "encoder", "exp_id_base": exp_id, "fold": fold,
        "n_folds": n_folds, "cv_folds_file": Path(cv_path).as_posix(),
        "config": {k: v for k, v in cfg.items() if k != "exp_id"}, "recipe": recipe_meta(cfg),
        "cost": cfg.get("cost"), "seed": cfg["seed"], "dry_run_limit": limit, "environment": environment(),
        "data": {**data_summary(data), "val_fold": len(val),
                 "class_weights": [round(float(w), 4) for w in res["class_weights"]]},
        "distill": res.get("distill"),
        "history": res["history"], "best_epoch": res["best_epoch"],
        "best": best_point(res["history"], res["best_epoch"]),
        "selection": "best evaluation point by validation-fold Macro F1 (early stopping); test never loaded",
        "metrics": metrics_json(val["label"], pred, {"lang": val["lang"], "script": val["script"]},
                                n_boot=0, seed=cfg["seed"]),
        "oof_file": oof_path.relative_to(ROOT).as_posix() if oof_path.resolve().is_relative_to(ROOT) else str(oof_path),
        "seconds_total": round(time.time() - t0, 1),
    }
    path = write_result(f"{exp_id}_fold{fold}", payload, rd / "cv")
    print(f"[{exp_id} fold {fold}] best epoch {res['best_epoch']} macroF1={payload['metrics']['macro_f1']} "
          f"againstF1={payload['metrics']['against_f1']} -> {path}", flush=True)
    return payload


# ============================================================================================ final fit


def train_final(cfg: dict, mode: str, epochs: float, limit: int | None = None, results_dir: Path | None = None,
                save_model_dir: str | None = None, force: bool = False, cv_summary: str | None = None,
                role: str = "final") -> dict:
    """Fixed-epoch fit without early stopping.

    mode "test-check": train on train + val (+ extra data), score the untouched test split once, plus the
                       evaluation-only sets in ``cfg["final_extra_eval"]`` (challenge set, noisy test copy) when
                       their files exist, and the balanced-prior Macro F1 (33/33/33 resampling, as in CV).
    mode "all":        train on ALL labelled Source A comments (train + val + test) (+ extra data); no scoring.
    role "safety_net": a model trained before CV has chosen anything; its card says so.
    """
    import json

    from terralens.evaluate import metrics_json
    from terralens.recipes import build_training_data
    from terralens.cv import balanced_prior_macro_f1, video_bootstrap

    if mode not in ("test-check", "all"):
        raise ValueError(f"mode must be test-check or all, got {mode!r}")
    set_seed(cfg["seed"])
    rd = Path(results_dir) if results_dir else (ROOT / "outputs" / "dryrun" if limit else ROOT / "results")
    exp_id = resolve_exp_id(cfg) + (cfg.get("exp_suffix") or "")
    out_json = rd / ("final_test_check.json" if mode == "test-check" else f"final_fit_{exp_id}.json")
    if mode == "test-check" and out_json.exists() and not force:
        raise SystemExit(f"{out_json} exists: the final system is scored on test once. Use --force only if the "
                         "final configuration itself changed.")
    splits = load_splits(limit=None)
    if mode == "test-check":
        a_train = pd.concat([splits["train"], splits["val"]], ignore_index=True)
        held, test = {"test": splits["test"]}, splits["test"]
    else:
        a_train = pd.concat([splits["train"], splits["val"], splits["test"]], ignore_index=True)
        held, test = {}, None
    data = build_training_data(cfg, a_train, held, near_dup=cfg["near_dup_check"])
    data["train"], data["stage1"] = _sample(data["train"], limit), _sample(data["stage1"], limit)
    test = _sample(test, limit)
    run = Runner(cfg)
    schedule = max(float(epochs), float(cfg["epochs"]))
    print(f"[final {mode} {exp_id}] model={cfg['model_name']} device={run.device} train={len(data['train'])} "
          f"stage1={len(data['stage1'])} epochs={epochs:g} (schedule spans {schedule:g})", flush=True)
    t0 = time.time()
    res = run.train_recipe(data, None, epochs=epochs, schedule_epochs=schedule, early_stop=False,
                           results_dir=results_dir)
    cv_ref = None
    if cv_summary:
        p = Path(cv_summary)
        p = p if p.is_absolute() else ROOT / p
        if p.exists():
            s = json.loads(p.read_text(encoding="utf-8"))
            cv_ref = {"file": p.relative_to(ROOT).as_posix() if p.resolve().is_relative_to(ROOT) else str(p),
                      "pooled_macro_f1": s.get("pooled", {}).get("macro_f1"),
                      "balanced_prior_macro_f1": s.get("balanced_prior", {}).get("mean"),
                      "selection_score": s.get("selection_score"), "median_best_epoch": s.get("median_best_epoch")}
    payload = {
        "kind": f"final_{mode.replace('-', '_')}", "exp_id_base": exp_id, "mode": mode, "role": role,
        "config": {k: v for k, v in cfg.items() if k != "exp_id"}, "recipe": recipe_meta(cfg), "seed": cfg["seed"],
        "epochs": float(epochs), "schedule_epochs": schedule, "early_stopping": False, "offsets": None,
        "dry_run_limit": limit, "environment": environment(), "cv_reference": cv_ref,
        "data": {**data_summary(data), "class_weights": [round(float(w), 4) for w in res["class_weights"]],
                 "source_a_rows": len(a_train),
                 "source_a_splits": "train+val" if mode == "test-check" else "train+val+test (all labelled)"},
        "distill": res.get("distill"), "history": res["history"], "seconds_total": None,
    }
    if mode == "test-check":
        logits = run.logits(test)
        pred = predict_labels(logits)
        m = metrics_json(test["label"], pred, {"lang": test["lang"], "script": test["script"]},
                         n_boot=cfg["n_boot"], seed=cfg["seed"])
        m["ci95_video"] = video_bootstrap(test["label"], pred, test["video_id"].values,
                                          draws=cfg["n_boot"], seed=cfg["seed"])
        m["balanced_prior"] = balanced_prior_macro_f1(test["label"].tolist(), pred, cfg["n_boot"], cfg["seed"])
        payload["test"] = m
        payload["note"] = "Only test scoring of the final system: fixed epochs from CV, no early stopping, no offsets."
        pdir = rd / "predictions"
        write_predictions(f"final_test_check_{exp_id}", "test", test, pred, logits, pdir)
        # evaluation-only robustness sets (never used for any choice)
        for name, rel in (cfg.get("final_extra_eval") or {}).items():
            path_e = Path(rel) if Path(rel).is_absolute() else ROOT / rel
            if not path_e.exists():
                payload.setdefault("extra_eval", {})[name] = {"source": str(rel), "status": "file not found"}
                print(f"  {name}: {rel} not found, skipped", flush=True)
                continue
            df_e = _sample(normalise_frame(pd.read_csv(path_e, dtype=str, keep_default_na=False)), limit)
            logits_e = run.logits(df_e)
            pred_e = predict_labels(logits_e)
            me = metrics_json(df_e["label"], pred_e, {"lang": df_e["lang"], "script": df_e["script"]},
                              n_boot=cfg["n_boot"], seed=cfg["seed"])
            me["balanced_prior"] = balanced_prior_macro_f1(df_e["label"].tolist(), pred_e, cfg["n_boot"], cfg["seed"])
            payload.setdefault("extra_eval", {})[name] = {"source": str(rel), **me}
            write_predictions(f"final_test_check_{exp_id}", name, df_e, pred_e, logits_e, pdir)
            print(f"  {name}: n={len(df_e)} macroF1={me['macro_f1']} againstF1={me['against_f1']}", flush=True)
        print(f"[final test-check {exp_id}] test macroF1={m['macro_f1']} againstF1={m['against_f1']} "
              f"by lang {m.get('by_lang')}", flush=True)
    payload["seconds_total"] = round(time.time() - t0, 1)
    path = write_result(out_json.stem, payload, rd)
    print(f"[final {mode} {exp_id}] -> {path}", flush=True)
    if save_model_dir:
        test_check = ROOT / "results" / "final_test_check.json"
        reported = {"cv": cv_ref, "test_check": None}
        if test_check.exists() and not limit:
            tc = json.loads(test_check.read_text(encoding="utf-8"))
            reported["test_check"] = {"file": "results/final_test_check.json",
                                      "macro_f1": tc.get("test", {}).get("macro_f1"),
                                      "against_f1": tc.get("test", {}).get("against_f1"),
                                      "ci95": tc.get("test", {}).get("ci95")}
        if role == "safety_net":
            note = ("SAFETY-NET MODEL, NOT THE SELECTED FINAL MODEL: trained before cross-validation chose a "
                    "configuration, so hosting and prediction can be built and tested early. Trained on ALL labelled "
                    "Source A comments (train + val + test) for a fixed number of epochs (the best epoch of an earlier "
                    "validation run), with no early stopping and no logit offsets. Replace it with the final fit of "
                    "the configuration chosen by CV.")
        elif mode == "all":
            note = ("Trained on ALL labelled Source A comments (train + val + test) plus the recipe's extra data, "
                    "for a fixed number of epochs chosen by CV, with no early stopping and no logit offsets. No "
                    "held-out data remains, so its reported metrics come from 5-fold CV (out-of-fold) and from the "
                    "single test check of the same configuration trained on train + val.")
        else:
            note = ("Trained on train + val (+ extra data) for a fixed number of epochs chosen by CV; scored once "
                    "on the untouched test split.")
        card_payload = {**payload, "val": None, "best_epoch": float(epochs), "role": role, "training_note": note,
                        "reported_metrics": reported,
                        "source_a_desc": payload["data"]["source_a_splits"]}
        out = save_model_with_card(run.model, run.tok, Path(save_model_dir) / exp_id, cfg, exp_id, card_payload,
                                   result_path=path)
        print(f"[final {mode} {exp_id}] saved model, tokenizer and model_card.json -> {out}", flush=True)
    return payload


# ============================================================================================ CLI


def apply_cli_recipe(cfg: dict, recipe_from: str | None) -> dict:
    if recipe_from:
        from terralens.recipes import recipe_from as _rf

        cfg = _rf(cfg, recipe_from)
    return cfg


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=None, help="override the config seed (exp_id gets _s<seed>)")
    p.add_argument("--model", default=None, help="override model_name (e.g. a tiny model for a dry run)")
    p.add_argument("--epochs", type=float, default=None)
    p.add_argument("--limit", type=int, default=None, help="dry run: N rows per frame; writes to outputs/dryrun/")
    p.add_argument("--results-dir", default=None)
    p.add_argument("--save-model-dir", default=None, help="also save the best model here (not in git)")
    p.add_argument("--extra-eval", nargs="*", default=None, metavar="NAME=PATH",
                   help="evaluation-only CSVs, e.g. challenge=data/challenge/challenge.csv")
    p.add_argument("--exp-suffix", default=None, help="appended to exp_id (e.g. _robust)")
    p.add_argument("--fold", type=int, default=None, help="CV mode: validate on this fold (0-4); test is never used")
    p.add_argument("--cv-folds", default="data/splits/cv_folds.csv", help="fold file (scripts/make_cv_folds.py)")
    p.add_argument("--recipe-from", default=None,
                   help="take the data-recipe keys (extra_*, class_weights_from, two_stage_epochs) from this config")
    p.add_argument("--extra-max-rows", type=int, default=None,
                   help="cap the extra rows (stratified by label x source_dataset); set by the GPU plan")
    args = p.parse_args(argv)
    cfg = load_config(args.config, {"seed": args.seed, "model_name": args.model, "epochs": args.epochs,
                                    "save_model_dir": args.save_model_dir, "exp_suffix": args.exp_suffix})
    cfg = apply_cli_recipe(cfg, args.recipe_from)
    if args.extra_max_rows is not None:
        cfg["extra_max_rows"] = args.extra_max_rows
    if args.extra_eval:
        cfg["extra_eval"] = dict(kv.split("=", 1) for kv in args.extra_eval)
    if args.limit:
        cfg["n_boot"] = 50
    if args.fold is not None:
        train_fold(cfg, args.fold, args.cv_folds, limit=args.limit, results_dir=args.results_dir)
    else:
        if cfg["epochs"] != int(cfg["epochs"]):
            p.error("fractional --epochs is only supported by scripts/final_fit.py")
        cfg["epochs"] = int(cfg["epochs"])
        train_and_evaluate(cfg, limit=args.limit, results_dir=args.results_dir)


if __name__ == "__main__":
    main()
