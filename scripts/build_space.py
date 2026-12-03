"""Assemble the self-contained Hugging Face Docker Space folder for the TerraLens web app, and optionally upload it.

The folder holds: Dockerfile, README.md (Space header: sdk docker, port 7860), requirements.txt (pinned, CPU
torch in the Dockerfile), app/ (FastAPI backend + static frontend, from deploy/space/app) and terralens/ (only the
package modules prediction needs, copied from src/terralens). docs/figures/architecture.png is copied into
app/static/ when it exists. app/static/llm_vote.json holds the test-check scores of the model combined with the LLM
vote, read from results/hybrid_test_check.json (the page shows them under the model-alone test numbers).

Without --push the folder is only built. With --push it is uploaded with huggingface_hub (token from the local
``hf auth login`` or the HF_TOKEN environment variable, never on the command line) and TERRALENS_MODEL is set as a
Space variable.

Usage:
    python scripts/build_space.py --out outputs/space
    python scripts/build_space.py --out outputs/space --model-id USER/terralens-model --push --space-id USER/terralens
    python scripts/build_space.py --out outputs/space --limit 3        # dry run: list the first 3 files, build nothing
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPACE_SRC = ROOT / "deploy" / "space"
PKG_SRC = ROOT / "src" / "terralens"
FIGURE = ROOT / "docs" / "figures" / "architecture.png"
# Every module the web app imports at prediction time (checked by tests/test_space_app.py).
MODULES = ["__init__.py", "inference.py", "language.py", "llm_api.py", "model_card.py", "model_inputs.py",
           "predict.py", "preprocess.py", "serving.py"]
# The LLM vote uses the labelling prompt (class definitions, ten-rule guideline, output format).
LLM_PROMPT = ROOT / "annotation" / "prompts" / "compact_system.md"
TOP_FILES = ["Dockerfile", "README.md", "requirements.txt"]
HYBRID_RESULTS = ROOT / "results" / "hybrid_test_check.json"
HYBRID_VARIANT = "gemini"
LLM_VOTE_NOTE = "optimistic: the voting LLM also helped label the data"


def llm_vote_scores(path: Path = HYBRID_RESULTS, variant: str = HYBRID_VARIANT) -> dict:
    """Test-check Macro F1 and Against F1 of the model + LLM vote, from the hybrid test check results file."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    v = d["variants"][variant]
    h = v["hybrid"]
    return {"macro_f1": round(float(h["macro_f1"]), 4), "against_f1": round(float(h["against_f1"]), 4),
            "llm": v.get("model"), "rows": d.get("rows"), "source": f"results/{Path(path).name}",
            "note": LLM_VOTE_NOTE}


def plan(out: Path) -> list[tuple[Path, Path]]:
    """(source, destination) pairs of every file in the Space folder."""
    pairs = [(SPACE_SRC / f, out / f) for f in TOP_FILES]
    app_src = SPACE_SRC / "app"
    pairs += [(p, out / "app" / p.relative_to(app_src)) for p in sorted(app_src.rglob("*"))
              if p.is_file() and "__pycache__" not in p.parts]
    pairs += [(PKG_SRC / m, out / "terralens" / m) for m in MODULES]
    pairs.append((LLM_PROMPT, out / "terralens" / "llm_system.md"))
    if FIGURE.is_file():
        pairs.append((FIGURE, out / "app" / "static" / "architecture.png"))
    return pairs


def build(out: str | Path, model_id: str | None = None) -> list[Path]:
    """Write the Space folder (replacing an older build) and return the files written."""
    out = Path(out)
    if out.exists():
        if not (out / "Dockerfile").is_file():
            raise SystemExit(f"{out} exists and is not a Space build (no Dockerfile); refusing to replace it")
        shutil.rmtree(out)
    written = []
    for src, dst in plan(out):
        if not src.is_file():
            raise SystemExit(f"missing {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        written.append(dst)
    vote = out / "app" / "static" / "llm_vote.json"
    vote.write_text(json.dumps(llm_vote_scores(), indent=2) + "\n", encoding="utf-8")
    written.append(vote)
    if model_id:
        readme = out / "README.md"
        readme.write_text(readme.read_text(encoding="utf-8").rstrip() + f"\n\nModel: https://huggingface.co/{model_id}\n",
                          encoding="utf-8")
    return written


def push(out: Path, space_id: str, model_id: str) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(space_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.add_space_variable(space_id, "TERRALENS_MODEL", model_id)
    api.upload_folder(folder_path=str(out), repo_id=space_id, repo_type="space",
                      commit_message="Update TerraLens web app", ignore_patterns=["__pycache__/*", "*.pyc"])
    return f"https://huggingface.co/spaces/{space_id} (app: {space_url(space_id)})"


def space_url(space_id: str) -> str:
    """USER/NAME -> https://user-name.hf.space (the address of a running Space)."""
    owner, name = space_id.split("/")
    sub = f"{owner}-{name}".lower().replace("_", "-").replace(".", "-")
    return f"https://{sub}.hf.space"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/space", help="output folder (default outputs/space)")
    ap.add_argument("--model-id", help="Hub model repo id(s) for TERRALENS_MODEL (comma-separated for an ensemble)")
    ap.add_argument("--push", action="store_true", help="upload the folder to --space-id (needs a write token)")
    ap.add_argument("--space-id", help="Hub Space id USER/NAME (with --push)")
    ap.add_argument("--limit", type=int, help="dry run: list the first N files that would be written, build nothing")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    if args.limit:
        pairs = plan(out)
        for src, dst in pairs[: args.limit]:
            print(f"{src.relative_to(ROOT)} -> {dst}")
        print(f"(dry run: {len(pairs)} files in total, nothing written)")
        return 0
    if args.push and not (args.space_id and args.model_id):
        print("--push needs --space-id USER/NAME and --model-id USER/MODEL", file=sys.stderr)
        return 2
    files = build(out, args.model_id)
    print(f"Built {out} ({len(files)} files, {sum(f.stat().st_size for f in files) / 1024:.0f} kB)"
          + ("" if FIGURE.is_file() else "; architecture.png not found, the page hides the figure"))
    if args.push:
        print("Uploaded: " + push(out, args.space_id, args.model_id))
    else:
        print("Not uploaded (no --push). Local test: docker build -t terralens " + str(out)
              + " && docker run -p 7860:7860 -e TERRALENS_MODEL=USER/MODEL terralens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
