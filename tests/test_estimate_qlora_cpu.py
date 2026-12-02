"""Tests for scripts/estimate_qlora_cpu.py (parameter count and the scaling formula, on the tiny model)."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("estimate_qlora_cpu", ROOT / "scripts" / "estimate_qlora_cpu.py")
eq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eq)

@pytest.fixture
def tiny_dir(tiny_encoder_dir):
    return Path(tiny_encoder_dir)


def test_non_embedding_params_excludes_embeddings(tiny_dir):
    non_emb, total = eq.non_embedding_params(tiny_dir)
    assert 0 < non_emb < total


def test_non_embedding_params_needs_weights(tmp_path):
    with pytest.raises(SystemExit):
        eq.non_embedding_params(tmp_path)


def test_estimate_scales_by_params_times_tokens(tiny_dir, tmp_path, monkeypatch):
    inp = tmp_path / "input.csv"
    inp.write_text("Id,text\n1,garmi badh rahi hai\n2,https://x.com\n3,climate change sach hai\n", encoding="utf-8")
    monkeypatch.setattr(eq, "mean_tokens", lambda texts, tok, claim, ml, prompt: 100.0 if prompt else 50.0)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: None)
    delivery = {"experiment_id": "d", "cli": {"rows_per_second": 10.0},
                "config": {"model": "m", "cpu_threads": 2}}
    res = eq.estimate(delivery, tiny_dir, inp, "Qwen/Qwen3-8B", None)
    p_enc, _ = eq.non_embedding_params(tiny_dir)
    ratio = eq.QWEN_NON_EMBEDDING_PARAMS * 100.0 / (p_enc * 50.0)
    assert res["estimated"] is True and res["config"]["rows_used_for_tokens"] == 2  # links-only row skipped
    assert res["compute_ratio_qlora_over_encoder"] == round(ratio, 1)
    assert res["estimated_qlora_cpu_rows_per_second"] == round(10.0 / ratio, 3)
