"""Token lengths of the train + val pool under the QLoRA prompt, to choose max_length for Qwen3 (CPU, tokenizer only).

For each comment (``preprocess.model_text``): its token count, and the length of the full training input at a given
max_length (``model_inputs.encode_inputs`` with ``prompt=True``: the comment is cut to max_length - 40 tokens and put
in the prompt template). Reports percentiles of comment length, the share of comments truncated at each max_length,
and the mean input length (used to scale the measured E4 training speed to another max_length).

Output: results/token_lengths.json (with --limit: outputs/dryrun/token_lengths.json)

Usage:
    python scripts/token_lengths.py                          # Qwen/Qwen3-4B tokenizer (Qwen3 models share it)
    python scripts/token_lengths.py --tokenizer Qwen/Qwen3-8B
    python scripts/token_lengths.py --limit 200              # dry run
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from terralens import CLAIM  # noqa: E402
from terralens.cv import load_cv_pool  # noqa: E402
from terralens.model_inputs import PROMPT_RESERVE, encode_inputs  # noqa: E402

MAX_LENGTHS = (128, 160, 192, 256)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokenizer", default="Qwen/Qwen3-4B")
    p.add_argument("--cv-folds", default="data/splits/cv_folds.csv")
    p.add_argument("--limit", type=int, default=None, help="dry run on N comments; writes to outputs/dryrun/")
    args = p.parse_args(argv)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    texts = load_cv_pool(args.cv_folds)["text"].tolist()
    if args.limit:
        texts = texts[: args.limit]
    comment = np.array([len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts])
    per_len = {}
    for m in MAX_LENGTHS:
        inp = np.array([len(x) for x in encode_inputs(tok, CLAIM, texts, m, prompt=True)["input_ids"]])
        per_len[str(m)] = {"comment_budget": m - PROMPT_RESERVE,
                           "share_truncated": round(float((comment > m - PROMPT_RESERVE).mean()), 4),
                           "mean_input_tokens": round(float(inp.mean()), 1)}
    pct = {str(q): round(float(np.percentile(comment, q)), 1) for q in (50, 75, 90, 95, 99)}
    out = {"experiment_id": "token_lengths", "script": "scripts/token_lengths.py", "seed": None,
           "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "config": {"tokenizer": args.tokenizer, "pool": "train + val (cv_folds.csv)", "n": len(texts),
                      "prompt_reserve": PROMPT_RESERVE, "dry_run_limit": args.limit},
           "comment_tokens_percentiles": pct, "comment_tokens_max": int(comment.max()),
           "by_max_length": per_len}
    path = ROOT / ("outputs/dryrun" if args.limit else "results") / "token_lengths.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"percentiles": pct, "by_max_length": per_len}, indent=1))
    print(f"wrote {path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
