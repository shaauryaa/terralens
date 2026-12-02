"""One-time test check of the hosted hybrid rule: fine-tuned model + LLM vote (0.7 / 0.3, fixed in advance).

Reads the local model's test-split scores written by the final test check
(results/predictions/final_test_check_<exp_id>_test.csv, logits per label), asks the LLM API for a label for each of
the test comments (texts only; gold labels are never sent), combines them with ``terralens.llm_api.combine`` and
writes results/hybrid_test_check.json: Macro F1, Against F1, accuracy, per-class, confusion matrix, per-language
and balanced-prior Macro F1 for the local model alone, the LLM alone (rows it answered) and the hybrid, plus API rows
used, requests and seconds. The rule is NOT tuned on these numbers.

Caveat recorded in the JSON: gemini-3.5-flash-lite also labelled the dataset, so its agreement with the gold labels
is optimistic and not a clean held-out estimate. gpt-oss-120b (Groq) was only the adjudicator on disagreements, so
the Groq variant is less circular.

LLM answers are cached in outputs/hybrid/<provider>_test_labels.json, so the API is called once per provider; a rerun
reuses the cache. Keys come from .env (GEMINI_API_KEY, GROQ_API_KEY) and are never printed.

Usage:
    python scripts/hybrid_test_check.py --providers gemini groq
    python scripts/hybrid_test_check.py --prefetch       # API calls only, answers cached, nothing scored
    python scripts/hybrid_test_check.py --limit 10      # dry run: 10 VAL comments, uniform local scores,
                                                         # output in outputs/hybrid/ (no results file)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from terralens import LABELS  # noqa: E402
from terralens.cv import balanced_prior_macro_f1  # noqa: E402
from terralens.evaluate import bootstrap_ci, evaluate  # noqa: E402
from terralens.llm_api import LOCAL_WEIGHT, PROVIDERS, LLMClient, combine  # noqa: E402
from terralens.reporting import now  # noqa: E402
from terralens.splits import load_splits  # noqa: E402

SEED = 42
OUT_DIR = ROOT / "outputs" / "hybrid"
RESULT = ROOT / "results" / "hybrid_test_check.json"
CAVEAT = ("gemini-3.5-flash-lite also labelled the dataset (with Claude Sonnet; gpt-oss-120b adjudicated "
          "disagreements), so the Gemini vote's agreement with the gold labels is optimistic and not a clean "
          "held-out estimate. The Groq variant (gpt-oss-120b, adjudicator only) is less circular but not free of it.")


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def load_local(path: Path, ids: list[str]) -> np.ndarray:
    df = pd.read_csv(path, dtype={"id": str}).set_index("id")
    missing = [i for i in ids if i not in df.index]
    if missing:
        raise SystemExit(f"{path}: {len(missing)} test ids missing (first {missing[:3]})")
    return softmax(df.loc[ids, [f"score_{lab}" for lab in LABELS]].to_numpy(dtype=float))


def metrics(gold, pred, lang) -> dict:
    r = evaluate(list(gold), list(pred), groups=list(lang))
    r["accuracy"] = float(np.mean(np.asarray(gold) == np.asarray(pred)))
    r["balanced_prior"] = balanced_prior_macro_f1(list(gold), list(pred))
    r["bootstrap_ci"] = bootstrap_ci(list(gold), list(pred))  # comment bootstrap, 1,000 resamples, 95%
    for k in ("confusion_matrix",):
        v = r[k]
        r[k] = v.to_dict() if hasattr(v, "to_dict") else v
    if "per_class" in r and hasattr(r["per_class"], "to_dict"):
        r["per_class"] = r["per_class"].to_dict()
    if "by_group" in r and hasattr(r["by_group"], "to_dict"):
        r["by_group"] = r["by_group"].to_dict()
    return r


def llm_labels(provider: str, texts: list[str], ids: list[str], cache: Path, max_seconds: float) -> tuple[list, dict]:
    if cache.is_file():
        c = json.loads(cache.read_text(encoding="utf-8"))
        if c["ids"] == ids:
            print(f"  {provider}: reusing cached answers {cache.relative_to(ROOT)}")
            return c["labels"], c["report"]
    from dotenv import dotenv_values

    key = (dotenv_values(ROOT / ".env").get(PROVIDERS[provider].env_key) or
           os.environ.get(PROVIDERS[provider].env_key, "")).strip()
    if not key:
        raise SystemExit(f"{PROVIDERS[provider].env_key} is not set")
    client = LLMClient([(PROVIDERS[provider], key)], max_seconds=max_seconds)
    labels, rep = client.label(texts, progress=lambda d, n: print(f"  {provider}: {d}/{n}", flush=True))
    rep["errors"] = rep["errors"][:20]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"ids": ids, "labels": labels, "report": rep, "provider": provider,
                                 "model": PROVIDERS[provider].model, "ts": now()}, ensure_ascii=False),
                     encoding="utf-8")
    return labels, rep


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp-id", default="cv_mmbert_r5", help="local model of the final test check")
    p.add_argument("--providers", nargs="+", choices=sorted(PROVIDERS), default=["gemini", "groq"])
    p.add_argument("--max-seconds", type=float, default=1800.0, help="LLM time budget per provider")
    p.add_argument("--limit", type=int, help="dry run on N validation comments with uniform local scores")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--force", action="store_true", help="overwrite results/hybrid_test_check.json")
    p.add_argument("--prefetch", action="store_true",
                   help="only ask the LLM API for the test comments and cache the answers in outputs/hybrid/ "
                        "(no local scores needed, no gold labels read, no results file written); the later "
                        "full run reuses the cache")
    return p.parse_args(argv)


def prefetch(args) -> None:
    """Call each provider once on the test texts and cache the answers; scores nothing."""
    df = load_splits()["test"]
    ids, texts = list(df["id"]), list(df["text"])
    for provider in args.providers:
        labels, rep = llm_labels(provider, texts, ids, OUT_DIR / f"{provider}_test_labels.json", args.max_seconds)
        answered = sum(lab is not None for lab in labels)
        print(f"{provider}: answered {answered}/{len(ids)}, {rep['requests']} requests, {rep['seconds']} s, "
              f"stopped={rep['stopped']}, errors={len(rep['errors'])}")


def main(argv=None) -> None:
    args = parse_args(argv)
    np.random.seed(args.seed)
    if args.prefetch:
        prefetch(args)
        return
    splits = load_splits()
    if args.limit:
        df = splits["val"].sample(min(args.limit, len(splits["val"])), random_state=args.seed).reset_index(drop=True)
        local = np.full((len(df), len(LABELS)), 1.0 / len(LABELS))
        local_src, out_path, tag = "uniform (dry run)", OUT_DIR / "hybrid_dryrun.json", "dryrun"
    else:
        df = splits["test"]
        pred_file = ROOT / "results" / "predictions" / f"final_test_check_{args.exp_id}_test.csv"
        if RESULT.is_file() and not args.force:
            raise SystemExit(f"{RESULT.relative_to(ROOT)} exists (the test check runs once); --force to rewrite it")
        if not pred_file.is_file():
            raise SystemExit(f"{pred_file.relative_to(ROOT)} not found: fetch the final test check first")
        local = load_local(pred_file, list(df["id"]))
        local_src, out_path, tag = str(pred_file.relative_to(ROOT).as_posix()), RESULT, "test"
    ids, texts, gold, lang = list(df["id"]), list(df["text"]), list(df["label"]), list(df["lang"])
    local_pred = [LABELS[i] for i in local.argmax(1)]
    out = {"experiment_id": "hybrid_test_check", "timestamp": now(), "seed": args.seed, "split": tag,
           "rows": len(df), "rule": f"p = {LOCAL_WEIGHT} * local probabilities + {round(1 - LOCAL_WEIGHT, 2)} * "
                                     f"one-hot(LLM label); label = argmax; fixed before this check, not tuned",
           "local_model": args.exp_id, "local_scores": local_src, "caveat": CAVEAT,
           "local_only": metrics(gold, local_pred, lang), "variants": {}}
    for provider in args.providers:
        cache = OUT_DIR / f"{provider}_{tag}_labels.json"
        labels, rep = llm_labels(provider, texts, ids, cache, args.max_seconds)
        hybrid = combine(local, labels, LOCAL_WEIGHT)
        hyb_pred = [LABELS[i] for i in hybrid.argmax(1)]
        answered = [i for i, lab in enumerate(labels) if lab is not None]
        out["variants"][provider] = {
            "model": PROVIDERS[provider].model, "api_rows_used": len(answered), "requests": rep["requests"],
            "seconds": rep["seconds"], "stopped": rep["stopped"], "errors": len(rep["errors"]),
            "labels_changed_by_llm": int(sum(a != b for a, b in zip(hyb_pred, local_pred))),
            "hybrid": metrics(gold, hyb_pred, lang),
            "llm_alone_on_answered_rows": metrics([gold[i] for i in answered], [labels[i] for i in answered],
                                                  [lang[i] for i in answered]) if answered else None,
        }
        h = out["variants"][provider]["hybrid"]
        print(f"{provider}: hybrid Macro F1 {h['macro_f1']:.4f}, Against F1 {h['against_f1']:.4f} "
              f"(local alone {out['local_only']['macro_f1']:.4f}); API rows {len(answered)}/{len(df)}, "
              f"{rep['requests']} requests, {rep['seconds']} s")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
