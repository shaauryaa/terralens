import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_paper", ROOT / "scripts" / "build_paper.py")
bp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bp)


def test_compile_commands_pdflatex_runs_bibtex():
    cmds = bp.compile_commands(["pdflatex", "-interaction=nonstopmode"])
    assert cmds[1] == ["bibtex", "main"]
    assert len(cmds) == 4


def test_compile_commands_tectonic_single_run():
    assert bp.compile_commands([r"C:\tools\tectonic.exe", "--keep-logs"]) == [
        [r"C:\tools\tectonic.exe", "--keep-logs", "main.tex"]]


def test_paper_figure_uses_its_own_source():
    assert bp.ARCH_TEX == ROOT / "paper" / "figures" / "architecture.tex"
    assert bp.ARCH_PDF == ROOT / "paper" / "figures" / "architecture.pdf"
    assert bp.ARCH_PDF.exists()


def test_dry_run_builds_nothing(capsys):
    assert bp.main(["--limit", "1"]) == 0
    assert "dry run" in capsys.readouterr().out


def test_paper_sections_exist_and_follow_style():
    """Every section is included; the text uses "we" (not "the authors"), spells out Natural Language
    Processing and has no draft captions left."""
    main = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    for sec in sorted((ROOT / "paper" / "sections").glob("*.tex")):
        assert f"\\input{{sections/{sec.stem}}}" in main
        text = sec.read_text(encoding="utf-8")
        assert "DRAFT:" not in text, sec.name
        assert "NLP" not in text, sec.name
        assert "the authors" not in text.lower(), sec.name
