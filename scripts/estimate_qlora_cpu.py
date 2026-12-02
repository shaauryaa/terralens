"""ESTIMATE (not a measurement) of QLoRA (Qwen3-4B + LoRA) prediction speed on CPU, from a measured mmBERT timing.

No Qwen3-4B weights are on this laptop, so the QLoRA model cannot be timed here. The estimate scales the measured
rows/second of the mmBERT model on the same file (results/delivery_check_<model>_t2.json, 2 torch threads like the
free Hugging Face Space) by compute per row, taken as (non-embedding parameters) x (input tokens per row):

    rows/s (QLoRA, CPU) ~= rows/s (mmBERT, measured) x (P_mmbert x T_mmbert) / (P_qwen x T_qwen)

    P_mmbert  non-embedding parameters counted from the saved model's safetensors (embedding tensors excluded)
    P_qwen    3.6e9: "Number of Parameters (Non-Embedding): 3.6B" on the Qwen3-4B model card (36 layers, hidden
              2560, MLP 9728, 32 query / 8 key-value heads of 128: 36 x 100.9M = 3.63e9); LoRA r=16 adds < 1%
    T_mmbert  mean tokens per row of the (claim, comment) pair at max_length 128, on the input file
    T_qwen    mean tokens per row of the QLoRA prompt at max_length 192 (terralens.model_inputs), counted with the
              Qwen3 tokenizer (shared by every Qwen3 size; the cached Qwen/Qwen3-8B copy is used)

Attention cost (quadratic in length) and dtype effects are ignored, so the real CPU speed is probably LOWER (bf16
matrix multiplication is slow on most CPUs; float32 weights need about 16 GB of RAM, more than a free Space offers).
Memory is reported from the parameter count (4.02e9 total parameters, Qwen3-4B model card).

Usage:
    python scripts/estimate_qlora_cpu.py
    python scripts/estimate_qlora_cpu.py --limit 50      # dry run, nothing written
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SEED = 42
QWEN_NON_EMBEDDING_PARAMS = 3.6e9
QWEN_TOTAL_PARAMS = 4.02e9
QWEN_SOURCE = "Qwen3-4B model card on Hugging Face: 4.0B parameters, 3.6B non-embedding, 36 layers"


def non_embedding_params(model_dir: Path) -> tuple[int, int]:
    """(non-embedding, total) parameter counts from the safetensors header (no weights are loaded)."""
    from safetensors import safe_open

    total = emb = 0
    for f in sorted(Path(model_dir).glob("*.safetensors")):
        with safe_open(str(f), framework="np") as st:
            for name in st.keys():
                n = 1
                for d in st.get_slice(name).get_shape():
                    n *= int(d)
                total += n
                if "embed" in name.lower():
                    emb += n
    if total == 0:
        raise SystemExit(f"no .safetensors weights in {model_dir}")
    return total - emb, total


def mean_tokens(texts: list[str], tokenizer, claim: str, max_length: int, prompt: bool) -> float:
    from terralens.model_inputs import encode_raw

    enc = encode_raw(tokenizer, claim, texts, max_length, prompt)
    lens = [len(x) for x in enc["input_ids"]]
    return sum(lens) / len(lens)


def estimate(delivery: dict, encoder_dir: Path, input_path: Path, qwen_tokenizer: str, limit: int | None) -> dict:
    from transformers import AutoTokenizer

    from terralens.inference import read_card
    from terralens.predict import read_input
    from terralens.preprocess import model_text

    card = read_card(encoder_dir)
    texts = [t for t in read_input(input_path)["text"].tolist() if model_text(t).strip()]
    if limit:
        texts = texts[:limit]
    enc_tok = AutoTokenizer.from_pretrained(encoder_dir)
    qwen_tok = AutoTokenizer.from_pretrained(qwen_tokenizer, local_files_only=True)
    t_enc = mean_tokens(texts, enc_tok, card["claim"], int(card["max_length"]), prompt=False)
    t_qwen = mean_tokens(texts, qwen_tok, card["claim"], 192, prompt=True)
    p_enc, p_enc_total = non_embedding_params(encoder_dir)

    measured = delivery["cli"]["rows_per_second"]
    ratio = (QWEN_NON_EMBEDDING_PARAMS * t_qwen) / (p_enc * t_enc)
    rps = measured / ratio
    return {
        "estimated": True,
        "note": "ESTIMATE, not a measurement: Qwen3-4B was not run on CPU. Real CPU speed is probably lower "
                "(attention and dtype costs ignored).",
        "config": {"delivery_check": delivery["experiment_id"], "encoder_model": str(encoder_dir.as_posix()),
                   "input": str(input_path.relative_to(ROOT).as_posix() if input_path.is_relative_to(ROOT)
                                else input_path),
                   "rows_used_for_tokens": len(texts), "qwen_tokenizer": qwen_tokenizer, "qlora_max_length": 192,
                   "encoder_max_length": int(card["max_length"]), "limit": limit, "seed": SEED},
        "measured_encoder": {"model": delivery["config"]["model"], "rows_per_second": measured,
                             "cpu_threads": delivery["config"]["cpu_threads"],
                             "non_embedding_params": p_enc, "total_params": p_enc_total,
                             "mean_tokens_per_row": round(t_enc, 1)},
        "qlora": {"base_model": "Qwen/Qwen3-4B", "non_embedding_params": QWEN_NON_EMBEDDING_PARAMS,
                  "total_params": QWEN_TOTAL_PARAMS, "params_source": QWEN_SOURCE,
                  "mean_tokens_per_row": round(t_qwen, 1)},
        "compute_ratio_qlora_over_encoder": round(ratio, 1),
        "estimated_qlora_cpu_rows_per_second": round(rps, 3),
        "estimated_qlora_cpu_minutes_per_1000_rows": round(1000 / rps / 60, 1),
        "estimated_weight_memory_gb": {"float32": round(QWEN_TOTAL_PARAMS * 4 / 1e9, 1),
                                       "bfloat16": round(QWEN_TOTAL_PARAMS * 2 / 1e9, 1),
                                       "nf4_4bit_cuda_only": round(QWEN_TOTAL_PARAMS * 0.5 / 1e9, 1)},
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--delivery", type=Path,
                   default=ROOT / "results" / "delivery_check_cv_mmbert_r0_safetynet_t2.json")
    p.add_argument("--encoder-model", type=Path, default=ROOT / "outputs" / "models" / "cv_mmbert_r0_safetynet")
    p.add_argument("--input", type=Path, default=ROOT / "outputs" / "mock" / "input.csv")
    p.add_argument("--qwen-tokenizer", default="Qwen/Qwen3-8B", help="any Qwen3 tokenizer in the local cache")
    p.add_argument("--limit", type=int, default=None, help="dry run on the first N rows; nothing is written")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    delivery = json.loads(args.delivery.read_text(encoding="utf-8"))
    res = estimate(delivery, args.encoder_model, args.input, args.qwen_tokenizer, args.limit)
    print(json.dumps({k: res[k] for k in ("compute_ratio_qlora_over_encoder", "estimated_qlora_cpu_rows_per_second",
                                          "estimated_qlora_cpu_minutes_per_1000_rows")}, indent=1))
    if args.limit:
        print("dry run (--limit): nothing written to results/")
        return
    from terralens.reporting import write_result

    print(f"wrote {write_result('qlora_cpu_estimate', {'script': 'scripts/estimate_qlora_cpu.py', **res})}")


if __name__ == "__main__":
    main()
