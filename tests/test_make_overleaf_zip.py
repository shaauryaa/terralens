import importlib.util
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_overleaf_zip", ROOT / "scripts" / "make_overleaf_zip.py")
moz = importlib.util.module_from_spec(spec)
spec.loader.exec_module(moz)


def _paper(tmp_path: Path) -> Path:
    paper = tmp_path / "paper"
    for rel in ("main.tex", "refs.bib", "sections/01_intro.tex", "figures/arch.pdf", "figures/arch.tex",
                "sections/old.aux"):
        f = paper / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x", encoding="utf-8")
    (paper / "TerraLens_paper.pdf").write_text("x", encoding="utf-8")
    return paper


def test_zip_has_main_at_root_and_no_build_outputs(tmp_path):
    paper = _paper(tmp_path)
    out = tmp_path / "o" / "z.zip"
    names = moz.write_zip(out, paper)
    with zipfile.ZipFile(out) as z:
        assert sorted(z.namelist()) == sorted(names)
    assert names[:2] == ["main.tex", "refs.bib"]
    assert "sections/01_intro.tex" in names and "figures/arch.pdf" in names
    assert "sections/old.aux" not in names and "TerraLens_paper.pdf" not in names


def test_real_paper_files_present():
    names = [p.as_posix() for p in moz.paper_files()]
    assert "main.tex" in names and "figures/architecture.pdf" in names


def test_dry_run_writes_nothing(tmp_path, capsys):
    out = tmp_path / "z.zip"
    assert moz.main(["--limit", "2", "--out", str(out)]) == 0
    assert not out.exists() and "dry run" in capsys.readouterr().out
