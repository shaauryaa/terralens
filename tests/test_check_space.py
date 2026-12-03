"""Tests for the results record written by scripts/check_space.py --results-json."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_space", ROOT / "scripts" / "check_space.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)

REPORT = {"base_url": "https://app", "input": "in.csv",
          "health": {"model": "cv_mmbert_r5", "cpu_threads": 2, "llm": "not configured", "load_seconds": 30.4},
          "classify_seconds": 0.7, "predict_file_seconds": 49.61,
          "summary": {"rows": 1000, "seconds": 46.95, "checks_passed": True},
          "problems": [], "label_differences_vs_local": 0}


def test_results_record_fields():
    rec = cs.results_record(REPORT, "hosted_check_azure", "2026-12-03T06:09:24+05:30", "outputs/x.json")
    assert rec["experiment_id"] == "hosted_check_azure" and rec["seed"] == 42
    assert (rec["model"], rec["cpu_threads"], rec["rows"]) == ("cv_mmbert_r5", 2, 1000)
    assert (rec["predict_file_seconds"], rec["server_seconds"]) == (49.61, 46.95)
    assert rec["checks_passed"] is True and rec["report"] == REPORT


def test_results_record_fails_on_problems():
    rec = cs.results_record({**REPORT, "problems": ["Id order"]}, "h", "t", "s")
    assert rec["checks_passed"] is False
