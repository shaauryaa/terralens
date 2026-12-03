"""Pack the paper sources into a zip for Overleaf (upload as "New Project > Upload Project").

Contents, paths relative to paper/ so main.tex sits at the zip root: main.tex, refs.bib, sections/*.tex and
figures/* (the built architecture.pdf included). No build outputs (PDF of the paper, .aux, .log) are packed.
With --compile the zip is unpacked into a temporary folder and compiled there with pdflatex + bibtex if installed,
else tectonic (on PATH or outputs/tools/), to check that it builds on its own.

Usage:
    python scripts/make_overleaf_zip.py                 # writes outputs/overleaf/TerraLens_overleaf.zip
    python scripts/make_overleaf_zip.py --compile       # and checks that the unpacked zip compiles
    python scripts/make_overleaf_zip.py --limit 5       # dry run: list the first 5 files, write nothing
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUT = ROOT / "outputs" / "overleaf" / "TerraLens_overleaf.zip"
SEED = 42  # no randomness here; kept for the project convention
SKIP_SUFFIXES = {".aux", ".log", ".out", ".bbl", ".blg", ".synctex.gz", ".fls", ".fdb_latexmk"}


def paper_files(paper: Path = PAPER) -> list[Path]:
    """main.tex, refs.bib, sections/ and figures/ (relative to paper/), sorted; build leftovers skipped."""
    files = [paper / "main.tex", paper / "refs.bib"]
    for sub in ("sections", "figures"):
        files += sorted(p for p in (paper / sub).rglob("*") if p.is_file() and p.suffix not in SKIP_SUFFIXES)
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"missing paper files: {missing}")
    return [p.relative_to(paper) for p in files]


def write_zip(out: Path, paper: Path = PAPER) -> list[str]:
    out.parent.mkdir(parents=True, exist_ok=True)
    names = [p.as_posix() for p in paper_files(paper)]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in names:
            z.write(paper / name, name)
    return names


def compile_zip(zip_path: Path) -> tuple[bool, str]:
    """Unpack into a temporary folder and compile main.tex; returns (ok, engine and page count or error tail)."""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(work)
        run = lambda cmd: subprocess.run(cmd, cwd=work, capture_output=True, text=True,  # noqa: E731
                                         encoding="utf-8", errors="replace")
        if shutil.which("pdflatex") and shutil.which("bibtex"):
            engine = "pdflatex + bibtex"
            steps = [["pdflatex", "-interaction=nonstopmode", "main.tex"], ["bibtex", "main"],
                     ["pdflatex", "-interaction=nonstopmode", "main.tex"],
                     ["pdflatex", "-interaction=nonstopmode", "main.tex"]]
        else:
            exe = shutil.which("tectonic") or next(
                (str(c) for c in (ROOT / "outputs" / "tools" / n for n in ("tectonic.exe", "tectonic")) if c.exists()),
                None)
            if exe is None:
                return False, "no LaTeX engine (pdflatex or tectonic) found"
            engine = "tectonic (pdflatex not installed)"
            steps = [[exe, "main.tex"]]
        for cmd in steps:
            proc = run(cmd)
            if proc.returncode != 0 and cmd[0] != "bibtex":
                return False, "\n".join((proc.stdout + proc.stderr).splitlines()[-30:])
        pdf = work / "main.pdf"
        if not pdf.exists():
            return False, "no main.pdf produced"
        import pymupdf

        with pymupdf.open(pdf) as doc:
            return True, f"{engine}: main.pdf, {doc.page_count} pages"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT, help="zip path (default outputs/overleaf/TerraLens_overleaf.zip)")
    p.add_argument("--compile", action="store_true", help="check that the unpacked zip compiles")
    p.add_argument("--limit", type=int, default=None, help="dry run: list the first N files, write nothing")
    args = p.parse_args(argv)

    if args.limit is not None:
        names = [n.as_posix() for n in paper_files()]
        print(f"dry run: {len(names)} files would go into {args.out}")
        for n in names[: args.limit]:
            print("  " + n)
        return 0
    names = write_zip(args.out)
    print(f"wrote {args.out} ({len(names)} files, {args.out.stat().st_size // 1024} kB)")
    if args.compile:
        ok, msg = compile_zip(args.out)
        print(("compiles: " if ok else "COMPILE FAILED: ") + msg)
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
