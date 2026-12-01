"""Upload a saved model folder (weights + tokenizer + model_card.json) to a Hugging Face Hub model repo.

The folder must have been written by ``terralens.models.encoder`` with ``--save-model-dir`` (it holds
model_card.json). README.md (the Hub page) is generated from model_card.json if it is missing, or always with
``--refresh-readme``. The token is read only from the HF_TOKEN environment variable or the local
``huggingface-cli login``; it is never passed on the command line.

Usage:
    python scripts/push_to_hub.py --model-dir outputs/models/e3_best_plus_bcd --repo-id USER/terralens-mmbert --dry-run
    python scripts/push_to_hub.py --model-dir outputs/models/e3_best_plus_bcd --repo-id USER/terralens-mmbert --private
    python scripts/push_to_hub.py --model-dir DIR --repo-id USER/NAME --limit 3     # dry run listing 3 files
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from terralens.model_card import README_FILE, read_card, render_hub_readme, write_hub_readme  # noqa: E402

WEIGHT_FILES = ("model.safetensors", "adapter_model.safetensors", "pytorch_model.bin", "adapter_model.bin",
                "model.safetensors.index.json")
IGNORE = ["*.tmp", ".git/*", "__pycache__/*"]


def list_files(model_dir: Path) -> list[tuple[str, int]]:
    """(relative path, size in bytes) of every file that would be uploaded."""
    model_dir = Path(model_dir)
    return sorted((p.relative_to(model_dir).as_posix(), p.stat().st_size)
                  for p in model_dir.rglob("*") if p.is_file() and ".git" not in p.parts
                  and "__pycache__" not in p.parts and p.suffix != ".tmp")


def check_model_dir(model_dir: Path) -> dict:
    """Validate the folder: model_card.json readable, weights and tokenizer present. Returns the card."""
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise SystemExit(f"{model_dir} is not a folder")
    try:
        card = read_card(model_dir)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    names = {p.name for p in model_dir.iterdir()}
    if not names & set(WEIGHT_FILES):
        raise SystemExit(f"{model_dir}: no weights found (expected one of {WEIGHT_FILES})")
    if "tokenizer_config.json" not in names:
        raise SystemExit(f"{model_dir}: no tokenizer files (tokenizer_config.json)")
    return card


def _size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return str(n)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--repo-id", required=True, help="USER/NAME of the Hub model repo (created if missing)")
    p.add_argument("--private", action="store_true", help="create the repo as private")
    p.add_argument("--dry-run", action="store_true", help="validate and list the files; upload nothing")
    p.add_argument("--refresh-readme", action="store_true", help="regenerate README.md from model_card.json")
    p.add_argument("--limit", type=int, default=None, help="list only the first N files; implies --dry-run")
    args = p.parse_args(argv)
    if args.repo_id.count("/") != 1:
        p.error("--repo-id must look like USER/NAME")
    if args.limit is not None:
        args.dry_run = True
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    card = check_model_dir(args.model_dir)
    readme_missing = not (args.model_dir / README_FILE).exists()
    files = list_files(args.model_dir)
    if readme_missing:
        files = sorted(files + [(README_FILE, len(render_hub_readme(card).encode("utf-8")))])
    shown = files[: args.limit] if args.limit else files
    print(f"Model: {card.get('exp_id')} ({card['model_type']}, base {card['base_model']})")
    print(f"Repo:  {args.repo_id} ({'private' if args.private else 'public'})")
    print(f"Files ({len(files)}, {_size(sum(s for _, s in files))}):")
    for name, size in shown:
        note = " (generated from model_card.json)" if name == README_FILE and (readme_missing or args.refresh_readme) else ""
        print(f"  {name:<40} {_size(size):>10}{note}")
    if len(shown) < len(files):
        print(f"  ... {len(files) - len(shown)} more")
    if args.dry_run:
        print("Dry run: nothing uploaded.")
        return 0

    if readme_missing or args.refresh_readme:
        write_hub_readme(args.model_dir, card)
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN") or None  # None -> the token saved by `huggingface-cli login`
    api = HfApi(token=token)
    api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    info = api.upload_folder(folder_path=str(args.model_dir), repo_id=args.repo_id, repo_type="model",
                             ignore_patterns=IGNORE,
                             commit_message=f"Upload {card.get('exp_id', 'model')} (git {card.get('git_commit')})")
    print(f"Uploaded to https://huggingface.co/{args.repo_id} ({getattr(info, 'commit_url', info)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
