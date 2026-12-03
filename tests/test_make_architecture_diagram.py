import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_architecture_diagram",
                                              ROOT / "scripts" / "make_architecture_diagram.py")
mad = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mad)


def test_source_has_marker_and_all_codes():
    tex = mad.SOURCE.read_text(encoding="utf-8")
    assert mad.deployed_value(tex) in mad.DEPLOYED_CHOICES
    assert {"LV", "HV"} <= set(mad.BLOCK_CODES)
    assert mad.missing_codes(tex) == []


def test_missing_codes_flags_box_and_legend():
    tex = "\\code{LV} \\code{HV} Legend\n  LV & LLM vote & OUT & Output \\\\\n"
    missing = mad.missing_codes(tex)
    assert "LV" not in missing  # box and legend row
    assert "HV" in missing      # box, no legend row
    assert "OUT" in missing     # legend row, no box


def test_hosted_vote_in_deployed_box_and_experiments_marked():
    tex = mad.SOURCE.read_text(encoding="utf-8")
    assert "fit=(ENC)(SM1)(gLV)(nLV)" in tex
    assert "file predictions only; model alone if no key" in tex
    assert "Prompted-LLM experiment (Qwen3-8B, CV only, not deployed)" in tex
    assert "QLoRA experiment (not deployed)" in tex


def test_set_deployed_replaces_marker_once():
    tex = "\\providecommand{\\TLdeployed}{pending}\n\\begin{document}x\\end{document}"
    out = mad.set_deployed(tex, "qlora")
    assert mad.deployed_value(out) == "qlora"
    assert out.count("TLdeployed") == 1


def test_set_deployed_rejects_bad_value_and_missing_line():
    with pytest.raises(ValueError):
        mad.set_deployed("\\providecommand{\\TLdeployed}{pending}", "bert")
    with pytest.raises(ValueError):
        mad.set_deployed("no marker here", "mmbert")


def test_dry_run_builds_nothing(tmp_path, capsys):
    assert mad.main(["--limit", "1", "--out-dir", str(tmp_path)]) == 0
    assert list(tmp_path.iterdir()) == []
    assert "dry run" in capsys.readouterr().out
