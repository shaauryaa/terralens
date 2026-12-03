import importlib.util
import re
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


def test_standalone_and_paper_sources_are_separate():
    assert mad.SOURCE == ROOT / "docs" / "figures" / "architecture.tex"
    assert mad.PAPER_SOURCE == ROOT / "paper" / "figures" / "architecture.tex"
    paper = mad.PAPER_SOURCE.read_text(encoding="utf-8")
    assert mad.missing_codes(paper) == []
    assert mad.deployed_value(paper) in mad.DEPLOYED_CHOICES


def test_three_lanes_compact_codes_and_optional_vote():
    tex = mad.SOURCE.read_text(encoding="utf-8")
    for lane in ("{(a) Data and annotation}", "{(b) Training and selection}", "{(c) Inference (deployed)}"):
        assert lane in tex
    for code in mad.BLOCK_CODES:                 # each box: code + name, then exactly one context line
        m = re.search(r"\{\\code\{%s\}([^\n]*)\};" % code, tex)
        assert m, code
        lines = m.group(1).split("\\\\")
        assert len(lines) == 2 and lines[1].strip().startswith(r"\dt "), code
        assert r"\dt" not in lines[0], code
    tr_box = re.search(r"\{\\code\{TR\}([^\n]*)\};", tex).group(1)
    assert not any(m in tr_box for m in ("mmBERT", "QLoRA", "Qwen"))  # TR box lists no candidate models
    assert len(mad.BLOCK_CODES) <= 19 and len(set(mad.BLOCK_CODES)) == len(mad.BLOCK_CODES)
    assert "fit=(LV)(HV)(nLV)" in tex          # hosted LLM vote marked as optional
    assert "-| (ENC.north)" in tex             # trained weights flow into the deployed encoder
    assert r"\kappa = 0.717" in tex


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
