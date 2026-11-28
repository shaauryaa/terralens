"""Write the public dataset release (ids and labels only) to data/release/.

Reads data/processed/source_a.csv and the fixed split id lists, and writes
    data/release/terralens_yt_labels.csv   comment_id, video_id, lang, script, split, label
    data/release/videos.csv                video_id, url, lang, split, n_comments, n_hi, n_bn
Comment text and author names are never written (YouTube terms, commenter privacy).

A video's ``lang`` is the language of most of its labelled comments; ``n_hi`` and ``n_bn`` give the mix.
The counts are checked against results/dataset_stats.json before anything is written. Nothing is random.

Usage:
    python scripts/make_release.py
    python scripts/make_release.py --limit 50     # dry run, prints a preview, writes nothing
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE_A = ROOT / "data" / "processed" / "source_a.csv"
SPLIT_DIR = ROOT / "data" / "splits"
STATS_JSON = ROOT / "results" / "dataset_stats.json"
OUT_DIR = ROOT / "data" / "release"

SPLITS = ("train", "val", "test")
LABEL_COLUMNS = ["comment_id", "video_id", "lang", "script", "split", "label"]
VIDEO_COLUMNS = ["video_id", "url", "lang", "split", "n_comments", "n_hi", "n_bn"]
VIDEO_URL = "https://www.youtube.com/watch?v={}"


def read_splits(split_dir: Path) -> dict[str, str]:
    """{comment id: split name} from the {train,val,test}_ids.txt files."""
    out: dict[str, str] = {}
    for name in SPLITS:
        for cid in (split_dir / f"{name}_ids.txt").read_text(encoding="utf-8").split():
            if cid in out:
                raise ValueError(f"comment {cid} is in two splits")
            out[cid] = name
    return out


def build_labels(source: pd.DataFrame, splits: dict[str, str]) -> pd.DataFrame:
    """One row per comment with only ids, language, script, split and label."""
    if source["id"].duplicated().any():
        raise ValueError("duplicate comment ids in the source file")
    split = source["id"].map(splits)
    if split.isna().any():
        raise ValueError(f"{int(split.isna().sum())} comments are in no split")
    out = source.assign(comment_id=source["id"], split=split)
    return out[LABEL_COLUMNS].reset_index(drop=True)


def build_videos(labels: pd.DataFrame) -> pd.DataFrame:
    """One row per video: URL, majority comment language, split and comment counts."""
    rows = []
    for video_id, part in labels.groupby("video_id", sort=True):
        if part["split"].nunique() != 1:
            raise ValueError(f"video {video_id} is in more than one split")
        n_hi = int((part["lang"] == "hi").sum())
        n_bn = int((part["lang"] == "bn").sum())
        rows.append({"video_id": video_id, "url": VIDEO_URL.format(video_id),
                     "lang": "hi" if n_hi >= n_bn else "bn", "split": part["split"].iloc[0],
                     "n_comments": len(part), "n_hi": n_hi, "n_bn": n_bn})
    return pd.DataFrame(rows, columns=VIDEO_COLUMNS)


def check_against_stats(labels: pd.DataFrame, videos: pd.DataFrame, stats: dict) -> list[str]:
    """Differences between the release and results/dataset_stats.json (empty list = all match)."""
    problems = []

    def compare(name, got, expected):
        if got != expected:
            problems.append(f"{name}: release {got}, dataset_stats {expected}")

    compare("rows", len(labels), stats["source_a_rows"])
    compare("videos", len(videos), stats["videos"])
    compare("videos_by_split", {s: int((videos["split"] == s).sum()) for s in SPLITS}, stats["videos_by_split"])
    for lab, n in stats["class_overall"].items():
        compare(f"label {lab}", int((labels["label"] == lab).sum()), n)
    for key, counts in stats["class_by_split_lang"].items():
        split, lang = key.split("/")
        part = labels[(labels["split"] == split) & (labels["lang"] == lang)]
        compare(key, {lab: int((part["label"] == lab).sum()) for lab in counts}, counts)
    for lang, counts in stats["script_by_lang"].items():
        part = labels[labels["lang"] == lang]
        compare(f"script {lang}", {s: int((part["script"] == s).sum()) for s in counts}, counts)
    return problems


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, default=SOURCE_A)
    p.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    p.add_argument("--stats", type=Path, default=STATS_JSON)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--limit", type=int, default=None, help="dry run on the first N rows; writes nothing")
    args = p.parse_args(argv)

    source = pd.read_csv(args.source, dtype=str, keep_default_na=False)
    if args.limit:
        source = source.head(args.limit)
    labels = build_labels(source, read_splits(args.split_dir))
    videos = build_videos(labels)
    print(f"comments: {len(labels)}; videos: {len(videos)}")
    if args.limit:
        print(videos.head().to_string(index=False))
        print("Dry run: nothing written.")
        return

    problems = check_against_stats(labels, videos, json.loads(args.stats.read_text(encoding="utf-8")))
    if problems:
        raise SystemExit("counts do not match, nothing written:\n  " + "\n  ".join(problems))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    labels.to_csv(args.out_dir / "terralens_yt_labels.csv", index=False, encoding="utf-8", lineterminator="\n")
    videos.to_csv(args.out_dir / "videos.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(f"counts match {args.stats.name}; wrote terralens_yt_labels.csv and videos.csv to {args.out_dir}")


if __name__ == "__main__":
    main()
