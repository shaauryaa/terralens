"""Build the standalone TerraLens architecture block diagram from its TikZ source.

Source: docs/figures/architecture.tex (standalone TikZ, a lighter version of the paper's Fig. 1: one-line boxes with
a code and a short name, details in the legend).
Output: docs/figures/architecture.pdf and docs/figures/architecture.png (300 dpi, rendered with pymupdf), used by
the README and the web app.

The paper keeps its own source, paper/figures/architecture.tex; scripts/build_paper.py --rebuild-figure compiles it
with the functions here. ``--source`` and ``--out-dir`` build any other copy.

Three lanes, drawn at the printed width of a full-width IEEE figure (7.16 in): (a) data and annotation, (b) training
and selection, (c) inference. Lane (c) is the deployed mmBERT path with the optional hosted LLM vote (LV: Gemini,
Groq fallback; HV: 0.7 x mmBERT probabilities + 0.3 x one-hot LLM label, file predictions only). The build stops if
a block code in BLOCK_CODES is missing from the source, so the figure and its legend stay complete.

The deployed-system marker is the macro ``\\TLdeployed`` at the top of the TikZ file (pending, mmbert, qlora or
ensemble). ``--deployed`` overrides it for one build without editing the source; to change it for good, edit the
``\\providecommand{\\TLdeployed}{...}`` line.

LaTeX engine: ``pdflatex`` if on PATH, else ``tectonic`` (on PATH or outputs/tools/tectonic(.exe)).

Usage:
    python scripts/make_architecture_diagram.py
    python scripts/make_architecture_diagram.py --deployed mmbert
    python scripts/make_architecture_diagram.py --limit 1      # dry run: show engine and commands, build nothing
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "figures" / "architecture.tex"
PAPER_SOURCE = ROOT / "paper" / "figures" / "architecture.tex"  # the paper's Fig. 1 (built by build_paper.py)
OUT_DIR = ROOT / "docs" / "figures"
DPI = 300
SEED = 42  # no randomness here; kept for the project convention
DEPLOYED_CHOICES = ("pending", "mmbert", "qlora", "ensemble")
BLOCK_CODES = ("YT", "CL", "L1", "L2", "AD", "SA", "SX",          # (a) data and annotation
               "RS", "TR", "CV", "FF",                            # (b) training and selection
               "IN", "PP", "PF", "ENC", "CH", "LV", "HV", "OUT")  # (c) inference (deployed)
MARKER_RE = re.compile(r"\\providecommand\{\\TLdeployed\}\{([a-z]*)\}")


def deployed_value(tex: str) -> str:
    """The deployed-system marker set in the TikZ source."""
    m = MARKER_RE.search(tex)
    if not m:
        raise ValueError("no \\providecommand{\\TLdeployed}{...} line in the TikZ source")
    return m.group(1)


def missing_codes(tex: str) -> list[str]:
    """Block codes from BLOCK_CODES that have no box (\\code{..}) or no legend row in the TikZ source."""
    legend = tex.split("Legend", 1)[-1]
    return [c for c in BLOCK_CODES
            if "\\code{%s}" % c not in tex or not re.search(r"^\s*%s\s*&|&\s*%s\s*&" % (c, c), legend, re.M)]


def set_deployed(tex: str, value: str) -> str:
    """Return the TikZ source with the deployed-system marker set to ``value``."""
    if value not in DEPLOYED_CHOICES:
        raise ValueError(f"deployed must be one of {DEPLOYED_CHOICES}, got {value!r}")
    deployed_value(tex)  # raises if the line is missing
    return MARKER_RE.sub(lambda _: "\\providecommand{\\TLdeployed}{%s}" % value, tex, count=1)


def find_engine() -> list[str] | None:
    """Command prefix of an available LaTeX engine, or None."""
    if shutil.which("pdflatex"):
        return ["pdflatex", "-interaction=nonstopmode", "-halt-on-error"]
    exe = shutil.which("tectonic")
    if not exe:
        for name in ("tectonic.exe", "tectonic"):
            cand = ROOT / "outputs" / "tools" / name
            if cand.exists():
                exe = str(cand)
                break
    return [exe, "--keep-logs"] if exe else None


def compile_pdf(tex: str, engine: list[str], workdir: Path) -> Path:
    src = workdir / "architecture.tex"
    src.write_text(tex, encoding="utf-8")
    proc = subprocess.run([*engine, src.name], cwd=workdir, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    pdf = workdir / "architecture.pdf"
    if proc.returncode != 0 or not pdf.exists():
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-40:])
        raise RuntimeError(f"LaTeX build failed (exit {proc.returncode}):\n{tail}")
    return pdf


def render_png(pdf: Path, png: Path, dpi: int = DPI) -> tuple[int, int]:
    import pymupdf

    with pymupdf.open(pdf) as doc:
        pix = doc[0].get_pixmap(dpi=dpi, alpha=False)
        pix.save(png)
        return pix.width, pix.height


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--deployed", choices=DEPLOYED_CHOICES, default=None,
                   help="override the deployed-system marker for this build (default: value in the source)")
    p.add_argument("--source", type=Path, default=SOURCE, help="TikZ source file")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR, help="where architecture.pdf / .png are written")
    p.add_argument("--dpi", type=int, default=DPI)
    p.add_argument("--limit", type=int, default=None, help="dry run: report engine and paths, build nothing")
    args = p.parse_args(argv)

    tex = args.source.read_text(encoding="utf-8")
    if args.deployed:
        tex = set_deployed(tex, args.deployed)
    missing = missing_codes(tex)
    if missing:
        print(f"block codes without a box or legend row: {', '.join(missing)}", file=sys.stderr)
        return 1
    engine = find_engine()
    print(f"source: {args.source}  deployed marker: {deployed_value(tex)}")
    print(f"engine: {' '.join(engine) if engine else 'NONE FOUND'}")
    if args.limit is not None:
        print(f"dry run: would write {args.out_dir / 'architecture.pdf'} and architecture.png at {args.dpi} dpi")
        return 0
    if engine is None:
        print("no LaTeX engine: install pdflatex or put tectonic in outputs/tools/", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        pdf = compile_pdf(tex, engine, Path(tmp))
        out_pdf = args.out_dir / "architecture.pdf"
        shutil.copyfile(pdf, out_pdf)
    w, h = render_png(out_pdf, args.out_dir / "architecture.png", args.dpi)
    print(f"wrote {out_pdf} and {args.out_dir / 'architecture.png'} ({w} x {h} px, {args.dpi} dpi)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
