import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_release", ROOT / "scripts" / "make_release.py")
make_release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_release)


def source():
    return pd.DataFrame({
        "id": ["c1", "c2", "c3", "c4"],
        "text": ["secret one", "secret two", "secret three", "secret four"],
        "label": ["Favour", "None", "Against", "None"],
        "lang": ["hi", "bn", "bn", "hi"],
        "script": ["latin", "bengali", "bengali", "devanagari"],
        "source": ["youtube"] * 4,
        "video_id": ["v1", "v2", "v2", "v2"],
        "tags": ["[]"] * 4,
    })


SPLIT = {"c1": "train", "c2": "test", "c3": "test", "c4": "test"}


def test_labels_have_no_text():
    labels = make_release.build_labels(source(), SPLIT)
    assert list(labels.columns) == make_release.LABEL_COLUMNS
    assert "secret" not in labels.to_csv()
    assert labels["split"].tolist() == ["train", "test", "test", "test"]


def test_labels_need_a_split_for_every_comment():
    with pytest.raises(ValueError):
        make_release.build_labels(source(), {"c1": "train"})


def test_videos_counts_and_majority_language():
    videos = make_release.build_videos(make_release.build_labels(source(), SPLIT))
    v2 = videos.set_index("video_id").loc["v2"]
    assert (v2["lang"], v2["split"], v2["n_comments"], v2["n_hi"], v2["n_bn"]) == ("bn", "test", 3, 1, 2)
    assert v2["url"] == "https://www.youtube.com/watch?v=v2"


def test_video_in_two_splits_is_rejected():
    with pytest.raises(ValueError):
        make_release.build_videos(make_release.build_labels(source(), {**SPLIT, "c4": "val"}))


def test_committed_release_matches_dataset_stats():
    """The files in data/release/ agree with results/dataset_stats.json and the fixed splits."""
    import json

    release = ROOT / "data" / "release"
    labels = pd.read_csv(release / "terralens_yt_labels.csv", dtype=str, keep_default_na=False)
    videos = pd.read_csv(release / "videos.csv", dtype={"video_id": str, "lang": str, "split": str})
    stats = json.loads((ROOT / "results" / "dataset_stats.json").read_text(encoding="utf-8"))
    assert list(labels.columns) == make_release.LABEL_COLUMNS
    assert make_release.check_against_stats(labels, videos, stats) == []
    splits = make_release.read_splits(ROOT / "data" / "splits")
    assert dict(zip(labels["comment_id"], labels["split"])) == splits
    assert int(videos["n_comments"].sum()) == len(labels)
