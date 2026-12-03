"""Build the TerraLens paper (paper/main.tex) into paper/TerraLens_paper.pdf.

Steps, in order:
  1. (with --rebuild-figure) compile the paper's architecture diagram paper/figures/architecture.tex into
     paper/figures/architecture.pdf, with the functions in scripts/make_architecture_diagram.py; without the flag
     the committed paper/figures/architecture.pdf is used as it is
  2. draw the data figures from results/*.json: scripts/make_paper_figures.py -> paper/figures/fig_*.pdf
  3. compile with pdflatex + bibtex if installed, else tectonic (on PATH or outputs/tools/)
  4. check the page limit and count "[pending]" markers.

The paper's Fig. 1 has its own source. The lighter standalone diagram in docs/figures/ (README, web app) is built
separately by scripts/make_architecture_diagram.py and is never copied into the paper.

Usage:
    python scripts/build_paper.py
    python scripts/build_paper.py --rebuild-figure     # first recompile paper/figures/architecture.tex
    python scripts/build_paper.py --skip-data-figures  # keep the existing paper/figures/fig_*.pdf
    python scripts/build_paper.py --limit 1            # dry run: report engine and paths, build nothing
"""
from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUT_PDF = PAPER / "TerraLens_paper.pdf"
ARCH_TEX = PAPER / "figures" / "architecture.tex"
ARCH_PDF = PAPER / "figures" / "architecture.pdf"
MAX_PAGES = 6
SEED = 42  # no randomness here; kept for the project convention
PENDING = "[pending]"


def _diagram_module():
    spec = importlib.util.spec_from_file_location("make_architecture_diagram",
                                                  ROOT / "scripts" / "make_architecture_diagram.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _figures_module():
    spec = importlib.util.spec_from_file_location("make_paper_figures", ROOT / "scripts" / "make_paper_figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compile_commands(engine: list[str]) -> list[list[str]]:
    """Commands that turn main.tex into main.pdf for the given engine prefix."""
    if Path(engine[0]).stem.lower() == "pdflatex":
        return [[*engine, "main.tex"], ["bibtex", "main"], [*engine, "main.tex"], [*engine, "main.tex"]]
    return [[*engine, "main.tex"]]  # tectonic runs bibtex and reruns by itself


def pdf_report(pdf: Path) -> tuple[int, int]:
    """(page count, number of "[pending]" markers in the text)."""
    import pymupdf

    with pymupdf.open(pdf) as doc:
        text = "".join(page.get_text() for page in doc)
        return doc.page_count, text.count(PENDING)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rebuild-figure", action="store_true",
                   help="recompile paper/figures/architecture.tex into paper/figures/architecture.pdf first")
    p.add_argument("--skip-data-figures", action="store_true", help="do not redraw paper/figures/fig_*.pdf")
    p.add_argument("--max-pages", type=int, default=MAX_PAGES)
    p.add_argument("--limit", type=int, default=None, help="dry run: report engine and paths, build nothing")
    args = p.parse_args(argv)

    diagram = _diagram_module()
    engine = diagram.find_engine()
    print(f"engine: {' '.join(engine) if engine else 'NONE FOUND'}")
    if args.limit is not None:
        print(f"dry run: would build {PAPER / 'main.tex'} -> {OUT_PDF} (max {args.max_pages} pages)")
        return 0
    if engine is None:
        print("no LaTeX engine: install pdflatex or put tectonic in outputs/tools/", file=sys.stderr)
        return 1
    if args.rebuild_figure:
        tex = ARCH_TEX.read_text(encoding="utf-8")
        missing = diagram.missing_codes(tex)
        if missing:
            print(f"block codes without a box or legend row in {ARCH_TEX}: {', '.join(missing)}", file=sys.stderr)
            return 1
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copyfile(diagram.compile_pdf(tex, engine, Path(tmp)), ARCH_PDF)
        print(f"rebuilt {ARCH_PDF}")
    if not args.skip_data_figures and _figures_module().main([]) != 0:
        return 1
    if not ARCH_PDF.exists():
        print(f"{ARCH_PDF} missing: run with --rebuild-figure", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "paper"
        shutil.copytree(PAPER, work, ignore=shutil.ignore_patterns(OUT_PDF.name, "main.pdf", "build"))
        for cmd in compile_commands(engine):
            proc = subprocess.run(cmd, cwd=work, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if proc.returncode != 0:
                tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-40:])
                print(f"build failed: {' '.join(cmd)}\n{tail}", file=sys.stderr)
                return 1
        shutil.copyfile(work / "main.pdf", OUT_PDF)

    pages, pending = pdf_report(OUT_PDF)
    print(f"wrote {OUT_PDF}: {pages} pages, {pending} '{PENDING}' markers")
    if pages > args.max_pages:
        print(f"over the page limit ({pages} > {args.max_pages}): tighten the text", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
