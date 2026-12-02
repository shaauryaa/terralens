"""Model folders: weights + tokenizer + ``model_card.json`` (+ a Hub ``README.md`` generated from the card).

``model_card.json`` is what prediction reads; nothing about a saved model is assumed:
    model_type       "encoder" (full fine-tuned weights) or "qlora" (LoRA adapter + classification head)
    base_model       Hugging Face id of the base model
    claim            the claim paired with every comment
    max_length       token limit used in training (long comments are truncated to it)
    input_format     "pair" (claim, comment) or "prompt" (PROMPT_TEMPLATE, decoder models)
    labels           label order of the classification head (index i -> labels[i])
    text_transform   version of preprocess.model_text used in training
    offsets          per-label logit offsets; null in every saved model (validation-tuned offsets made test worse
                     in 9 of 13 runs), only applied by prediction when asked explicitly
    training_data    sources and row counts
    training_note    free text; for a final model trained on all labelled data it says so and that its metrics
                     come from cross-validation and the single test check (``reported_metrics``)
    seed, exp_id, results_file, val_metrics, git_commit, git_dirty, created, environment
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from terralens import LABELS

CARD_FILE = "model_card.json"
README_FILE = "README.md"
CARD_VERSION = 1
MODEL_TYPES = ("encoder", "qlora")
REQUIRED = ("model_type", "base_model", "claim", "max_length", "labels", "text_transform")
ROOT = Path(__file__).resolve().parents[2]


def git_commit(root: Path = ROOT) -> tuple[str | None, bool | None]:
    """(commit hash, working tree has uncommitted changes) or (None, None) outside a git checkout."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10)
        if head.returncode != 0:
            return None, None
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                               capture_output=True, text=True, timeout=10)
        return head.stdout.strip(), bool(dirty.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None, None


def _val_summary(val: dict | None) -> dict | None:
    if not val:
        return None
    return {"n": val.get("n"), "macro_f1": val.get("macro_f1"), "against_f1": val.get("against_f1"),
            "accuracy": val.get("accuracy"),
            "per_class_f1": {k: v.get("f1") for k, v in (val.get("per_class") or {}).items()}}


def build_card(cfg: dict, exp_id: str, payload: dict | None = None, result_path: Path | None = None) -> dict:
    """Card for a model trained by ``terralens.models.encoder.train_and_evaluate``."""
    from terralens.model_inputs import PROMPT_TEMPLATE
    from terralens.preprocess import TEXT_TRANSFORM_VERSION
    from terralens.reporting import environment

    payload = payload or {}
    qlora = bool(cfg.get("qlora"))
    data = payload.get("data") or {}
    commit, dirty = git_commit()
    if result_path is not None:
        result_path = Path(result_path)
        result_file = (str(result_path.resolve().relative_to(ROOT)).replace("\\", "/")
                       if result_path.resolve().is_relative_to(ROOT) else str(result_path))
    else:
        result_file = None
    return {
        "card_version": CARD_VERSION,
        "model_type": "qlora" if qlora else "encoder",
        "base_model": cfg["model_name"],
        "claim": cfg["claim"],
        "max_length": int(cfg["max_length"]),
        "input_format": "prompt" if qlora else "pair",
        "prompt_template": PROMPT_TEMPLATE if qlora else None,
        "labels": list(LABELS),
        "text_transform": TEXT_TRANSFORM_VERSION,
        "offsets": None,
        "training_data": {
            "sources": [f"data/processed/source_a.csv ({payload.get('source_a_desc') or 'train split'})"]
                       + list(cfg.get("extra_train") or []),
            "recipe": {k: cfg.get(k) for k in ("recipe", "extra_exclude", "extra_only_labels", "extra_caps",
                                                "extra_priority", "extra_weight", "class_weights_from",
                                                "two_stage_epochs", "extra_max_rows") if cfg.get(k) not in (None, [], {}, 0)} or None,
            "extra_max_rows": cfg.get("extra_max_rows"),
            "rows": data.get("train"),
            "rows_by_source": data.get("train_by_source"),
            "rows_by_label": data.get("train_label"),
            "class_weights": data.get("class_weights"),
            "dry_run_limit": payload.get("dry_run_limit"),
        },
        "seed": cfg.get("seed"),
        "exp_id": exp_id,
        "results_file": result_file,
        "best_epoch": payload.get("best_epoch"),
        "val_metrics": _val_summary(payload.get("val")),
        "role": payload.get("role", "experiment"),
        "training_note": payload.get("training_note"),
        "reported_metrics": payload.get("reported_metrics"),
        "qlora": cfg.get("qlora"),
        "git_commit": commit,
        "git_dirty": dirty,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": environment(),
    }


def write_card(out_dir: Path, card: dict) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / CARD_FILE
    path.write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def read_card(model_dir: Path) -> dict:
    """Read and validate ``model_card.json``. Raises ValueError with a clear message if anything is off."""
    path = Path(model_dir) / CARD_FILE
    if not path.exists():
        raise ValueError(f"{path} not found: every model folder needs a model_card.json "
                         f"(saved by terralens.models.encoder with --save-model-dir)")
    card = json.loads(path.read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED if k not in card]
    if missing:
        raise ValueError(f"{path}: missing fields {missing}")
    if card["model_type"] not in MODEL_TYPES:
        raise ValueError(f"{path}: model_type {card['model_type']!r} is not one of {MODEL_TYPES}")
    labels = card["labels"]
    if sorted(labels) != sorted(LABELS) or len(labels) != len(LABELS):
        raise ValueError(f"{path}: labels {labels} are not exactly {LABELS} (in some order)")
    offsets = card.get("offsets")
    if offsets is not None:
        if isinstance(offsets, dict):
            if set(offsets) != set(labels):
                raise ValueError(f"{path}: offsets keys {sorted(offsets)} do not match labels")
        elif len(offsets) != len(labels):
            raise ValueError(f"{path}: offsets must have one value per label")
    return card


def card_offsets(card: dict) -> list[float] | None:
    """Offsets in the card's label order, or None when the card has none (or all zero)."""
    off = card.get("offsets")
    if off is None:
        return None
    vals = [float(off[lab]) for lab in card["labels"]] if isinstance(off, dict) else [float(v) for v in off]
    return vals if any(v != 0 for v in vals) else None


def _fmt(x) -> str:
    return "n/a" if x is None else f"{x:.4f}" if isinstance(x, float) else str(x)


def render_hub_readme(card: dict) -> str:
    """Hub model page, filled from the card (every number comes from the card's val_metrics)."""
    vm = card.get("val_metrics") or {}
    pcf = vm.get("per_class_f1") or {}
    td = card.get("training_data") or {}
    base = card["base_model"]
    kind = ("QLoRA adapter (LoRA weights + classification head) on " if card["model_type"] == "qlora"
            else "Fine-tuned ") + f"`{base}`"
    lines = [
        "---",
        "library_name: " + ("peft" if card["model_type"] == "qlora" else "transformers"),
        f"base_model: {base}",
        "language:\n- hi\n- bn",
        "pipeline_tag: text-classification",
        "tags:\n- stance-detection\n- climate-change\n- terralens",
        "---",
        "",
        f"# TerraLens stance classifier: {card.get('exp_id', 'model')}",
        "",
        f"{kind}. Predicts the stance of a Hindi or Bengali YouTube comment (native script, romanised or "
        f"code-mixed) toward the claim \"{card['claim']}\".",
        "",
        f"- Labels (head order): {', '.join(card['labels'])}",
        f"- Input: {'(claim, comment) sentence pair' if card.get('input_format') == 'pair' else 'prompt'}, "
        f"max_length {card['max_length']} tokens (longer comments are truncated)",
        f"- Text transform: `{card['text_transform']}` (`terralens.preprocess.model_text`)",
        f"- Logit offsets: {'none' if card_offsets(card) is None else card['offsets']}",
        f"- Seed: {card.get('seed')}; git commit: `{card.get('git_commit')}`",
        "",
    ]
    if card.get("training_note"):
        lines += ["## How this model was trained", "", card["training_note"], ""]
    rm = card.get("reported_metrics") or {}
    if rm:
        cv, tc = rm.get("cv") or {}, rm.get("test_check") or {}
        cv_file = cv.get("file", "not run yet")
        lines += ["## Reported metrics", "",
                  "| Estimate | Macro F1 | Source |", "|---|---:|---|",
                  f"| 5-fold CV, pooled out-of-fold | {_fmt(cv.get('pooled_macro_f1'))} | {cv_file} |",
                  f"| 5-fold CV, balanced class mix | {_fmt(cv.get('balanced_prior_macro_f1'))} | {cv_file} |",
                  f"| Test check (train + val fit, scored once) | {_fmt(tc.get('macro_f1'))} | "
                  f"{tc.get('file', 'not run yet')} |", ""]
    if vm:
        lines += [
            "## Validation metrics",
            "",
            "Validation = real YouTube comments from held-out videos (video-grouped split).",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| n | {_fmt(vm.get('n'))} |",
            f"| Macro F1 | {_fmt(vm.get('macro_f1'))} |",
            f"| Against F1 | {_fmt(vm.get('against_f1'))} |",
            f"| Accuracy | {_fmt(vm.get('accuracy'))} |",
        ]
        lines += [f"| F1 {lab} | {_fmt(pcf.get(lab))} |" for lab in card["labels"]]
    lines += [
        "",
        "## Training data",
        "",
        *[f"- {s}" for s in td.get("sources") or []],
        f"- rows: {_fmt(td.get('rows'))}; by label: {td.get('rows_by_label')}",
        "",
        "## Use",
        "",
        "```bash",
        "pip install -e .   # from the TerraLens repository",
        "python -m terralens.predict --input input.csv --model <this repo id> --group-id 11",
        "python -m terralens.predict --text \"<comment>\" --model <this repo id>",
        "```",
        "",
        "`input.csv` needs the columns `Id` and `text`; the output `output_11.csv` has `Id,label` in the input order.",
        "",
    ]
    return "\n".join(lines)


def write_hub_readme(model_dir: Path, card: dict | None = None) -> Path:
    model_dir = Path(model_dir)
    card = card or read_card(model_dir)
    path = model_dir / README_FILE
    path.write_text(render_hub_readme(card), encoding="utf-8")
    return path


def save_model_with_card(model, tokenizer, out_dir: Path, cfg: dict, exp_id: str, payload: dict | None = None,
                         result_path: Path | None = None) -> Path:
    """Save weights (QLoRA: the adapter with its classification head), tokenizer, model_card.json, README.md."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    card = build_card(cfg, exp_id, payload, result_path)
    write_card(out_dir, card)
    write_hub_readme(out_dir, card)
    return out_dir
