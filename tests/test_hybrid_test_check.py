"""scripts/hybrid_test_check.py without the API: metrics and the JSON layout on a dry run."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import hybrid_test_check as htc  # noqa: E402


@pytest.mark.skipif(not (ROOT / "data" / "splits" / "val_ids.txt").is_file(), reason="splits not present")
def test_dry_run_writes_metrics(tmp_path, monkeypatch):
    def fake_labels(provider, texts, ids, cache, max_seconds):
        return ["Against" if i % 2 else None for i in range(len(texts))], {
            "requests": 1, "seconds": 0.1, "stopped": None, "errors": []}

    monkeypatch.setattr(htc, "llm_labels", fake_labels)
    monkeypatch.setattr(htc, "OUT_DIR", tmp_path)
    try:
        htc.main(["--limit", "6", "--providers", "groq"])
    except SystemExit as e:  # source data not present on this machine
        pytest.skip(str(e))
    out = json.loads((tmp_path / "hybrid_dryrun.json").read_text(encoding="utf-8"))
    v = out["variants"]["groq"]
    assert out["rows"] == 6 and v["api_rows_used"] == 3
    # uniform local scores: every answered row takes the LLM label, the rest the first label (Favour)
    assert v["labels_changed_by_llm"] == 3
    assert "macro_f1" in v["hybrid"] and "balanced_prior" in v["hybrid"] and "caveat" in out
    ci = v["hybrid"]["bootstrap_ci"]
    assert {"macro_f1", "against_f1", "per_class_f1"} <= set(ci) and "Favour" in ci["per_class_f1"]
    assert "bootstrap_ci" in out["local_only"]


@pytest.mark.skipif(not (ROOT / "data" / "splits" / "test_ids.txt").is_file(), reason="splits not present")
def test_prefetch_caches_without_results(tmp_path, monkeypatch):
    seen = {}

    def fake_labels(provider, texts, ids, cache, max_seconds):
        seen[provider] = (len(ids), cache.name)
        return [None] * len(ids), {"requests": 0, "seconds": 0.0, "stopped": None, "errors": []}

    monkeypatch.setattr(htc, "llm_labels", fake_labels)
    monkeypatch.setattr(htc, "OUT_DIR", tmp_path)
    monkeypatch.setattr(htc, "RESULT", tmp_path / "hybrid_test_check.json")
    try:
        htc.main(["--prefetch", "--providers", "gemini", "groq"])
    except SystemExit as e:  # source data not present on this machine
        pytest.skip(str(e))
    assert seen["gemini"][1] == "gemini_test_labels.json" and seen["groq"][1] == "groq_test_labels.json"
    assert seen["gemini"][0] > 0 and not (tmp_path / "hybrid_test_check.json").exists()
