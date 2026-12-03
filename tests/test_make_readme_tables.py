"""Tests for scripts/make_readme_tables.py (README results block from results/*.json only)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_readme_tables", ROOT / "scripts" / "make_readme_tables.py")
mrt = importlib.util.module_from_spec(_spec)
sys.modules["make_readme_tables"] = mrt
_spec.loader.exec_module(mrt)


def _write(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def test_empty_results_are_pending(tmp_path):
    block = mrt.build_block(tmp_path)
    assert block.startswith(mrt.START) and block.endswith(mrt.END)
    assert "Selected system: pending." in block
    assert "| `cv_mmbert_r0` | mmBERT base, R0: YouTube comments only | pending |" in block
    assert "| E4 | QLoRA Qwen3-4B | pending | pending | pending |" in block


def test_numbers_come_from_files(tmp_path):
    pooled = {"macro_f1": 0.6512, "against_f1": 0.4, "ci95_video": {"macro_f1": [0.6, 0.7]},
              "by_lang": {"hi": {"macro_f1": 0.64}, "bn": {"macro_f1": 0.66}}}
    _write(tmp_path / "cv" / "cv_mmbert_r1_summary.json",
           {"pooled": pooled, "balanced_prior": {"mean": 0.6}, "selection_score": 0.6256})
    _write(tmp_path / "cv" / "cv_mmbert_r9_summary.json", {"pooled": pooled, "dry_run": True})
    _write(tmp_path / "cv" / "selection_stage_a.json", {"chosen": "cv_mmbert_r1"})
    _write(tmp_path / "e4_qlora.json", {"val": {"macro_f1": 0.687},
                                        "test": {"macro_f1": 0.6778, "against_f1": 0.4186,
                                                 "ci95": {"macro_f1": [0.5978, 0.7415]}}})
    _write(tmp_path / "final_test_check.json", {"config": {"exp_id": "cv_mmbert_r1"},
                                                "test": {"macro_f1": 0.62, "against_f1": 0.3, "accuracy": 0.8}})
    block = mrt.build_block(tmp_path)
    assert "| `cv_mmbert_r1` (selected) | mmBERT base, R1" in block
    assert "0.651 [0.600, 0.700] | 0.400 | 0.600 | 0.626 | 0.640 | 0.660 |" in block
    assert "`cv_mmbert_r9` | cv_mmbert_r9 | pending" in block  # dry-run summaries are never reported
    assert "Selected system: `cv_mmbert_r1`." in block
    assert "| E4 | QLoRA Qwen3-4B | 0.687 | 0.678 [0.598, 0.742] | 0.419 |" in block
    assert "| `cv_mmbert_r1` | 0.620 | 0.300 | 0.800 | pending | pending |" in block


def test_tested_system_differs_from_selected_and_hybrid_row(tmp_path):
    pooled = {"macro_f1": 0.7, "against_f1": 0.5, "by_lang": {}}
    _write(tmp_path / "cv" / "ens_x_nested_summary.json",
           {"pooled": pooled, "balanced_prior": {"mean": 0.7}, "selection_score": 0.7, "folds_present": [0, 1, 2]})
    _write(tmp_path / "cv" / "selection_final.json", {"chosen": "ens_x_nested"})
    _write(tmp_path / "final_test_check.json", {"exp_id_base": "cv_mmbert_r5", "config": {},
                                                "test": {"macro_f1": 0.56, "against_f1": 0.14, "accuracy": 0.8,
                                                         "balanced_prior": {"mean": 0.48}}})
    _write(tmp_path / "hybrid_test_check.json",
           {"local_model": "cv_mmbert_r5",
            "variants": {"g": {"model": "llm-x", "hybrid": {
                "macro_f1": 0.64, "against_f1": 0.28, "accuracy": 0.84,
                "by_group": {"macro_f1": {"hi": 0.58, "bn": 0.79}}, "balanced_prior": {"mean": 0.55},
                "bootstrap_ci": {"macro_f1": [0.56, 0.71], "against_f1": [0.07, 0.48]}}}}})
    block = mrt.build_block(tmp_path)
    assert "| `ens_x_nested` (selected) | ens_x_nested | 0.700 |" in block
    assert "| 0-2 |" in block
    assert "The CV-selected system `ens_x_nested` has no test check." in block
    assert "| `cv_mmbert_r5` | 0.560 | 0.140 | 0.800 | pending | pending | 0.480 |" in block
    assert ("| `cv_mmbert_r5` + llm-x vote (0.7 / 0.3) * | 0.640 [0.560, 0.710] | 0.280 [0.070, 0.480] | 0.840 | "
            "0.580 | 0.790 | 0.550 |") in block
    assert "Optimistic" in block


def test_replace_block_keeps_surroundings():
    text = f"intro\n{mrt.START}\nold\n{mrt.END}\noutro\n"
    assert mrt.replace_block(text, f"{mrt.START}new{mrt.END}") == f"intro\n{mrt.START}new{mrt.END}\noutro\n"
    with pytest.raises(ValueError):
        mrt.replace_block("no markers", "x")


def test_delivery_rows(tmp_path):
    assert "Delivery checks" not in mrt.build_block(tmp_path)
    _write(tmp_path / "delivery_check_m.json",
           {"config": {"model": "outputs/models/m", "cpu_threads": 2}, "o6_met": True, "o6_ids_preserved_pct": 100.0,
            "cli": {"rows_in": 1000, "seconds": 120.5},
            "app_local": {"seconds": 118.2, "identical_to_cli_file": True}})
    block = mrt.build_block(tmp_path)
    assert "| `outputs/models/m` | 2 | 1000 | 100.0% (yes) | yes | 120.5 s | 118.2 s | not measured |" in block


def test_hosted_check_fills_matching_row_only(tmp_path):
    for name, threads in (("m", 2), ("m", 8)):
        _write(tmp_path / f"delivery_check_{name}_{threads}.json",
               {"config": {"model": f"outputs/models/{name}", "cpu_threads": threads}, "o6_met": True,
                "o6_ids_preserved_pct": 100.0, "cli": {"rows_in": 1000, "seconds": 120.5},
                "app_local": {"seconds": 118.2, "identical_to_cli_file": True}})
    _write(tmp_path / "hosted_check_azure.json",
           {"experiment_id": "hosted_check_azure", "model": "m", "cpu_threads": 2, "llm": "not configured",
            "predict_file_seconds": 49.61, "checks_passed": True, "label_differences_vs_local": 0})
    block = mrt.build_block(tmp_path)
    assert "| `outputs/models/m` | 2 | 1000 | 100.0% (yes) | yes | 120.5 s | 118.2 s | 49.61 s |" in block
    assert "| `outputs/models/m` | 8 | 1000 | 100.0% (yes) | yes | 120.5 s | 118.2 s | not measured |" in block
    assert "`results/hosted_check_azure.json`" in block and "LLM vote not configured" in block


def test_failed_hosted_check_is_ignored(tmp_path):
    _write(tmp_path / "hosted_check_x.json", {"model": "m", "cpu_threads": 2, "predict_file_seconds": 5.0,
                                               "checks_passed": False})
    assert mrt.hosted_checks(tmp_path) == []
