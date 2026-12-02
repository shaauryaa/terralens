"""Tests for scripts/demo.py (model lookup and the committed 20-row sample)."""

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("demo", ROOT / "scripts" / "demo.py")
demo = importlib.util.module_from_spec(_spec)
sys.modules["demo"] = demo
_spec.loader.exec_module(demo)


def _model(d: Path) -> None:
    d.mkdir(parents=True)
    (d / "model_card.json").write_text("{}", encoding="utf-8")


def test_find_model_prefers_explicit_then_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TERRALENS_MODEL", "env/model")
    assert demo.find_model("given/model", tmp_path) == "given/model"
    assert demo.find_model(None, tmp_path) == "env/model"


def test_find_model_prefers_final_over_safetynet(tmp_path, monkeypatch):
    monkeypatch.delenv("TERRALENS_MODEL", raising=False)
    assert demo.find_model(None, tmp_path) is None
    (tmp_path / "no_card").mkdir()
    assert demo.find_model(None, tmp_path) is None
    _model(tmp_path / "cv_mmbert_r0_safetynet")
    assert demo.find_model(None, tmp_path).endswith("cv_mmbert_r0_safetynet")
    _model(tmp_path / "cv_mmbert_r1")
    assert demo.find_model(None, tmp_path).endswith("cv_mmbert_r1")


def test_sample_input_format():
    df = pd.read_csv(demo.SAMPLE, dtype=str, keep_default_na=False)
    assert list(df.columns) == ["Id", "text"] and len(df) == 20
    assert df["Id"].is_unique and (df["text"].str.strip() != "").all()
    assert {"003", "abc-11"} <= set(df["Id"])
