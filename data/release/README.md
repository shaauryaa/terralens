# TerraLens dataset: stance toward climate change in Hindi and Bengali YouTube comments

**Task.** Given a YouTube comment in Hindi or Bengali (native script, romanised, or code-mixed with English),
classify the writer's stance toward the claim **"Climate change and global warming is a serious concern."**

| Label | The writer... |
|---|---|
| **Favour** | agrees that climate change is real, serious or worth acting on |
| **Against** | denies it, calls it a hoax or exaggeration, or dismisses it |
| **None** | takes no position (off-topic, about the video, pure questions, spam, unclear) |

The full rules and worked examples are in the [labelling guideline](../../annotation/guidelines.md).

**This release holds IDs and labels only. It has no comment text and no author names** (see
[Why there is no text](#why-there-is-no-text)).

## Files

| File | Rows | Columns |
|---|---:|---|
| [`terralens_yt_labels.csv`](terralens_yt_labels.csv) | 3,825 | `comment_id`, `video_id`, `lang` (`hi` / `bn`), `script` (`devanagari` / `bengali` / `latin` / `mixed`), `split` (`train` / `val` / `test`), `label` |
| [`videos.csv`](videos.csv) | 64 | `video_id`, `url`, `lang`, `split`, `n_comments`, `n_hi`, `n_bn` |

- `n_comments` counts the labelled comments of a video in this release, not all comments on YouTube.
- A video's `lang` is the language of most of its labelled comments. Some videos have both; `n_hi` and `n_bn`
  give the mix.
- The split is grouped by video: all comments of a video are in the same split. It matches
  [`data/splits/`](../splits/).

## Counts

From [`results/dataset_stats.json`](../../results/dataset_stats.json).

| | Comments | Favour | Against | None |
|---|---:|---:|---:|---:|
| **All** | 3,825 | 814 | 100 | 2,911 |
| Hindi | 2,377 | 637 | 66 | 1,674 |
| Bengali | 1,448 | 177 | 34 | 1,237 |

| Split | Videos | Comments | Favour | Against | None |
|---|---:|---:|---:|---:|---:|
| train | 43 | 2,765 | 584 | 60 | 2,121 |
| val | 11 | 522 | 74 | 19 | 429 |
| test | 10 | 538 | 156 | 21 | 361 |

| Split and language | Favour | Against | None |
|---|---:|---:|---:|
| train, Hindi | 438 | 37 | 1,218 |
| train, Bengali | 146 | 23 | 903 |
| val, Hindi | 72 | 12 | 273 |
| val, Bengali | 2 | 7 | 156 |
| test, Hindi | 127 | 17 | 183 |
| test, Bengali | 29 | 4 | 178 |

| Script | Hindi | Bengali |
|---|---:|---:|
| Devanagari | 900 | 0 |
| Bengali | 0 | 1,106 |
| Latin (romanised) | 1,404 | 306 |
| Mixed | 73 | 36 |

Against is rare, so report Macro F1 and Against F1, not accuracy alone.

## How it was collected

Comments were collected with the **YouTube Data API v3** by
[`scripts/collect_youtube.py`](../../scripts/collect_youtube.py): keyword search for Hindi and Bengali climate
videos (queries in [`configs/youtube_search.yaml`](../../configs/youtube_search.yaml), including some aimed at
sceptical videos), screening of the candidate videos for relevance and language, then fetching top-level
comments and replies with a cap per video. [`scripts/merge_and_dedup.py`](../../scripts/merge_and_dedup.py)
removed empty, emoji-only, English, other-language, too-short and duplicate comments.

## How it was labelled

The labels are made by LLMs, **not by human annotators**.

1. **Claude** and **Gemini** each labelled every comment with the same
   [guideline](../../annotation/guidelines.md). They agree on 88.72% of comments, **Cohen's kappa 0.717**.
2. **gpt-oss-120b** adjudicated the disagreements. Where it matched one of the two labels, that label was used.
3. The 31 comments on which all three disagreed were dropped.

Checks of the annotators against human-labelled data are in
[`results/llm_gold_check.json`](../../results/llm_gold_check.json).

## Why there is no text

The YouTube API terms restrict redistributing comment content, and the commenters did not agree to be part of
a dataset. Publishing IDs lets others rebuild the data while a comment that its author has deleted stays
deleted. No author names, channel IDs or profile URLs were stored at collection time.

## Re-fetching the text

You need a [YouTube Data API v3 key](https://developers.google.com/youtube/v3/getting-started) in the
`YOUTUBE_API_KEY` environment variable. `comments.list` takes up to 50 IDs per call, so the whole set needs
77 calls. Run this from the repository root after installing the project (`pip install -r requirements.txt
&& pip install -e .`):

```python
import os

import pandas as pd
from googleapiclient.discovery import build

from terralens.preprocess import clean_text

youtube = build("youtube", "v3", developerKey=os.environ["YOUTUBE_API_KEY"])
labels = pd.read_csv("data/release/terralens_yt_labels.csv", dtype=str, keep_default_na=False)

text = {}
ids = labels["comment_id"].tolist()
for start in range(0, len(ids), 50):
    response = youtube.comments().list(
        part="snippet", id=",".join(ids[start:start + 50]), textFormat="plainText").execute()
    for item in response.get("items", []):
        snippet = item["snippet"]
        text[item["id"]] = clean_text(snippet.get("textOriginal") or snippet.get("textDisplay", ""))

data = labels.rename(columns={"comment_id": "id"}).assign(source="youtube")
data["text"] = data["id"].map(text)
data = data.dropna(subset=["text"])          # comments that are no longer available
print(f"re-fetched {len(data)} of {len(labels)} comments")
data.to_csv("data/raw/refetched.csv", index=False, encoding="utf-8")   # data/raw/ is not in git
```

Comments or videos that have since been deleted or made private will be missing, and edited comments return
their new text, so a rebuilt copy may not match ours exactly. Use of the re-fetched text is subject to the
YouTube API Services Terms of Service.

To regenerate these two CSV files from a local `data/processed/source_a.csv`, run
`python scripts/make_release.py`.

## English training-only data (not included here)

Four public English sources were used for **training only**, after translation into Hindi or Bengali. They are
not redistributed here; get them from their authors, under their terms.

| Source | Link | Rows prepared |
|---|---|---:|
| Twitter Climate Change Sentiment Dataset (Kaggle) | <https://www.kaggle.com/datasets/edqian/twitter-climate-change-sentiment-dataset> | 38,488 |
| GWSD (global warming stance in news) | <https://github.com/yiweiluo/GWStance> | 2,050 |
| ClimateStance (Reddit) | <https://github.com/roopalv54/finegrained-climate-change-social-media> | 6,208 Reddit + 303 human-labelled |
| SemEval-2016 Task 6, climate target | <https://aclanthology.org/S16-1003/> | 564 |

"Rows prepared" is the size of each file after download and label mapping
([`results/external_datasets.json`](../../results/external_datasets.json)); only a subset was translated.
[`scripts/download_external.py`](../../scripts/download_external.py) rebuilds the files, and
[`data/DATASHEET.md`](../DATASHEET.md) documents each source and its licence status.

Validation and test contain only the real YouTube comments listed above.
