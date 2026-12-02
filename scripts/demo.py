"""Live demo of TerraLens on a laptop CPU (no GPU, no API keys, no downloads).

Steps (each prints a header):
    1. Dataset   key counts from results/dataset_stats.json (total, per class, per language, per split)
    2. Predict   runs the submission command, python -m terralens.predict, on the 20-row sample
                 data/sample/sample_input.csv with a saved model and prints Id, label and text for each row,
                 then checks that the Ids came back unchanged and in order. The model is --model if given, else
                 $TERRALENS_MODEL, else a saved model in outputs/models/ with a model_card.json (the final
                 model first, then the CV safety-net model). Skipped with a message if no saved model exists (weights are not in git).
    3. Results   rebuilds reports/results.md (scripts/make_results_table.py) and
                 reports/figures/results_macro_f1.png (scripts/plot_results.py), then prints the main table
    4. Tests     pytest -q

Run it with scripts/demo.ps1 (Windows) or scripts/demo.sh, which switch Hugging Face to offline mode first.
Seed 42. The prediction file goes to a temporary folder, never over a real output_11.csv.

Usage:
    python scripts/demo.py
    python scripts/demo.py --model outputs/models/cv_mmbert_r0_safetynet
    python scripts/demo.py --skip-tests          # steps 1-3 only
    python scripts/demo.py --limit 5             # predict only the first 5 sample rows
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SAMPLE = ROOT / "data" / "sample" / "sample_input.csv"
MODELS = ROOT / "outputs" / "models"
SEED = 42
LABELS = ("Favour", "Against", "None")
LANG = {"hi": "Hindi", "bn": "Bengali"}


def header(n: int, title: str) -> None:
    print(f"\n{'=' * 72}\n  STEP {n}  {title}\n{'=' * 72}", flush=True)


def run(cmd: list[str]) -> int:
    print("$ " + " ".join(cmd), flush=True)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""),
           # keep the demo output readable: no model-loading reports or progress bars
           "TRANSFORMERS_VERBOSITY": "error", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    return subprocess.run(cmd, cwd=ROOT, env=env).returncode


# ---------------------------------------------------------------- step 1
def dataset_lines(ds: dict) -> list[str]:
    def cls(c: dict) -> str:
        return "  ".join(f"{lab} {c[lab]:>5,}" for lab in LABELS)

    lines = [f"Source A: {ds['source_a_rows']:,} labelled YouTube comments from {ds['videos']} videos",
             f"  all       {cls(ds['class_overall'])}"]
    for k in ("hi", "bn"):
        c = ds["class_by_lang"][k]
        lines.append(f"  {LANG[k]:<9} {cls(c)}   total {sum(c.values()):>5,}")
    for k in ("train", "val", "test"):
        c = ds["class_by_split"][k]
        lines.append(f"  {k:<9} {cls(c)}   total {sum(c.values()):>5,}  ({ds['videos_by_split'][k]} videos)")
    return lines


def step_dataset() -> None:
    header(1, "Dataset (results/dataset_stats.json)")
    for line in dataset_lines(json.loads((RESULTS / "dataset_stats.json").read_text(encoding="utf-8"))):
        print(line)


# ---------------------------------------------------------------- step 2
def find_model(explicit: str | None, models_dir: Path = MODELS) -> str | None:
    """--model, else $TERRALENS_MODEL, else a saved model folder in outputs/models/ (one with model_card.json).

    A final model (any folder whose name does not end in _safetynet) is preferred over the CV safety-net model.
    """
    if explicit:
        return explicit
    if os.environ.get("TERRALENS_MODEL"):
        return os.environ["TERRALENS_MODEL"]
    found = sorted(d for d in models_dir.glob("*") if (d / "model_card.json").exists())
    found.sort(key=lambda d: d.name.endswith("_safetynet"))
    return found[0].as_posix() if found else None


def step_predict(model: str | None, limit: int) -> None:
    header(2, f"Predict: python -m terralens.predict on {SAMPLE.relative_to(ROOT).as_posix()}")
    if model is None:
        print("SKIPPED: no saved model found in outputs/models/ (model weights are not in git). "
              "Pass --model or set TERRALENS_MODEL. Carrying on.")
        return
    import pandas as pd

    out = Path(tempfile.mkdtemp(prefix="terralens_demo_"))
    inp = SAMPLE
    if limit < 20:
        inp = out / "sample_input.csv"
        pd.read_csv(SAMPLE, dtype=str, keep_default_na=False).head(limit).to_csv(inp, index=False)
    code = run([sys.executable, "-m", "terralens.predict", "--input", str(inp), "--model", model,
                "--group-id", "11", "--out-dir", str(out), "--seed", str(SEED)])
    pred_path = out / "output_11.csv"
    if code != 0 or not pred_path.exists():
        print(f"SKIPPED: prediction did not finish (exit code {code}). Carrying on.")
        return
    src = pd.read_csv(inp, dtype=str, keep_default_na=False)
    pred = pd.read_csv(pred_path, dtype=str, keep_default_na=False)
    print(f"\nModel: {model}\n")
    for pid, lab, text in zip(pred["Id"], pred["label"], src["text"]):
        short = text if len(text) <= 60 else text[:57] + "..."
        print(f"  {pid:<7} {lab:<8} {short}")
    same = list(pred["Id"]) == list(src["Id"])
    print(f"\nIds unchanged and in order: {'yes' if same else 'NO'}; label counts: "
          + ", ".join(f"{k} {v}" for k, v in pred["label"].value_counts().items()))
    print("The sample comments were written for the demo and have no gold labels: this shows the command works, "
          "it is not an evaluation.")


# ---------------------------------------------------------------- step 3
def main_table(md: str) -> list[list[str]]:
    """Rows of the first table under '## 1. Main results' in reports/results.md (header row first)."""
    part = md.split("## 1.", 1)[1].split("\n## ", 1)[0]
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in part.splitlines()
            if line.strip().startswith("|")]
    return [r for r in rows if not all(set(c) <= set("-: ") for c in r)]


def step_results() -> None:
    header(3, "Results: rebuild reports/results.md and the results figure")
    run([sys.executable, "scripts/make_results_table.py"])
    run([sys.executable, "scripts/plot_results.py"])
    rows = main_table((ROOT / "reports" / "results.md").read_text(encoding="utf-8"))
    head = rows[0]
    keep = [head.index(c) for c in ("Exp", "ID", "Val Macro F1", "Test Macro F1 [95% CI]", "Test Against F1 [95% CI]")]
    table = [[r[i] for i in keep] for r in rows]
    widths = [max(len(r[j]) for r in table) for j in range(len(keep))]
    print()
    for n, r in enumerate(table):
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)))
        if n == 0:
            print("  ".join("-" * w for w in widths))


# ---------------------------------------------------------------- step 4
def step_tests() -> int:
    header(4, "Tests: pytest -q")
    return run([sys.executable, "-m", "pytest", "-q"])


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help="saved model folder or Hub repo id (default: see the docstring)")
    p.add_argument("--limit", type=int, default=20, help="predict only the first N sample rows (default 20)")
    p.add_argument("--skip-tests", action="store_true")
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    start = time.time()
    step_dataset()
    step_predict(find_model(args.model), args.limit)
    step_results()
    code = 0 if args.skip_tests else step_tests()
    print(f"\n{'=' * 72}\n  Demo finished in {time.time() - start:.0f} s"
          + ("" if code == 0 else f"  (pytest exit code {code})") + f"\n{'=' * 72}")
    sys.exit(code)


if __name__ == "__main__":
    main()
