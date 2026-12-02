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
    for code in ["IN", "PP", "PF", "TK", "ENC", "QB", "LA", "CH", "SM", "EN", "OUT",
                 "SA", "SB", "SC", "SD", "RS", "CW", "CV", "FF", "PL", "LP", "L1", "L2", "AD"]:
        assert f"\\code{{{code}}}" in tex, code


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
