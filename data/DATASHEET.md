# TerraLens datasheet

TerraLens-YT: Hindi and Bengali YouTube comments labelled for their stance toward the claim **"Climate change
and global warming is a serious concern."** (Favour / Against / None), plus training-only data derived from
English stance datasets. Every number below comes from a file in `results/`, written by the script named
next to it (`results/dataset_stats.json` from `scripts/dataset_stats.py` unless stated otherwise).

## Overview

| Source | What it is | How it was made | Rows | Favour / Against / None | Used for |
|---|---|---|---:|---|---|
| **A** YouTube comments | Real Hindi and Bengali comments under 64 climate videos | collected through the YouTube Data API v3; labelled by LLM annotators | 3,825 | 814 / 100 / 2,911 | train, validation, test, CV |
| **B** translated | English stance data machine-translated into Hindi and Bengali | IndicTrans2 (`naklitechie/indictrans2-en-indic-dist-200M`, an ungated mirror of the 200M distilled en-indic model) | 7,991 | hi 895 / 2,138 / 962; bn 902 / 2,158 / 936 | training only |
| **C** romanised | Latin-script copies of native-script Source A train rows and of B | rule-based romaniser, `scripts/transliterate.py` | 3,053 | not recorded in a results file | training only |
| **D** synthetic | Hard comments (negation, sarcasm, implicit stance, code-mixed, romanised) | generated with Generative AI (gemini-3.5-flash-lite), kept where two LLM labellers agree | 470 | 106 / 177 / 187 | training only |
| Challenge set | Negation, sarcasm, implicit and topic-not-target comments | generated with Generative AI (gemini-3.5-flash-lite), kept where two LLM labellers agree | 217 | 58 / 55 / 104 | evaluation only |
| Noisy test copy | The 538 test comments with character noise and romanisation | `scripts/perturb.py`, seed 42 | 538 | same as test | evaluation only |

Rules: only Source A (real YouTube comments) is used for validation and test. B, C and D are training-only and
passed a near-duplicate check against validation, test, the noisy test copy and the challenge set (char_wb 3-5-gram
TF-IDF, cosine > 0.9): 0 rows were dropped from any of them (`results/near_dup_check.json`). The public release
(`data/release/`) holds comment IDs, video IDs, languages, splits and labels only, no comment text and no author
attributes.

## Annotation scheme

**Classes.** *Favour*: the writer agrees climate change / global warming is real, serious, harmful, urgent or
worth acting on (including worry about heat, floods or melting glaciers as signs of it, and mocking deniers).
*Against*: the writer denies it or calls it a hoax, propaganda, Western agenda or exaggeration, says it is natural
and so not a concern, or mocks people who worry about it. *None*: no position on the claim (off-topic, about the
video or channel, greetings, spam, pure questions, neutral facts, politics or blame without a view on seriousness,
or genuinely unclear).

**Guideline** (`annotation/guidelines.md`, 10 decision rules): (1) target, not topic: mentioning weather is not a
stance; (2) intended meaning wins, so sarcasm is labelled by what it means; (3) negation is resolved ("not a lie"
is Favour); (4) implicit stance counts if a reasonable reader would infer it; (5) blame without judgement is None;
(6) genuine questions are None, rhetorical questions with a clear lean get that lean; (7) mixed comments get the
dominant final position, or None if balanced; (8) praise for the video alone is None; (9) script and language do
not change the rules; (10) below about 60% confidence, choose None.

**Annotators.** Two LLMs label every item with the same guideline: Claude Sonnet (in a separate session) and
gemini-3.5-flash-lite. Where they disagree, `openai/gpt-oss-120b` (on Groq) adjudicates: its label is used when it
matches one of the two. The 31 three-way splits are dropped. No annotator model is reported as a baseline.

**Agreement and checks** (`results/annotation_agreement.json`, `results/llm_gold_check.json`): Cohen's kappa
Claude vs Gemini 0.7173 on 3,856 kept items (88.72% agreement; Hindi 0.6994, Bengali 0.735); Fleiss' kappa of
the three annotators 0.784 on a 300-comment sample (n = 294) drawn from items where Claude and Gemini already agree,
so it is **biased upward**. Gold check against 303 human-labelled English ClimateStance Reddit comments: Macro F1
Claude 0.637, Gemini 0.641, gpt-oss-120b 0.608 (details below). A native-speaker check of the Hindi and Bengali
labels is not measured yet.

## Statistics of Source A

| | Favour | Against | None | Total |
|---|---:|---:|---:|---:|
| All | 814 | 100 | 2,911 | 3,825 |
| Hindi | 637 | 66 | 1,674 | 2,377 |
| Bengali | 177 | 34 | 1,237 | 1,448 |

| Language | Native script | Latin (romanised) | Mixed scripts |
|---|---:|---:|---:|
| Hindi | 900 (Devanagari) | 1,404 | 73 |
| Bengali | 1,106 (Bengali) | 306 | 36 |

| Split | Videos | Favour | Against | None | Total | Hindi (F / A / N) | Bengali (F / A / N) |
|---|---:|---:|---:|---:|---:|---|---|
| train | 43 | 584 | 60 | 2,121 | 2,765 | 438 / 37 / 1,218 | 146 / 23 / 903 |
| val | 11 | 74 | 19 | 429 | 522 | 72 / 12 / 273 | 2 / 7 / 156 |
| test | 10 | 156 | 21 | 361 | 538 | 127 / 17 / 183 | 29 / 4 / 178 |

**Cross-validation folds** (`results/cv_folds.json`, `scripts/make_cv_folds.py`): train + val (3,287 comments,
54 videos) are split into 5 video-grouped folds (StratifiedGroupKFold on label x language, seed 42; every fold has
both languages, at least 10 Against comments and at least one Bengali video with Against). Test is not used.

| Fold | Videos | Comments | Favour | Against | None | Hindi (F / A / N) | Bengali (F / A / N) |
|---|---:|---:|---:|---:|---:|---|---|
| 0 | 8 | 616 | 131 | 24 | 461 | 110 / 13 / 236 | 21 / 11 / 225 |
| 1 | 11 | 717 | 148 | 15 | 554 | 100 / 8 / 349 | 48 / 7 / 205 |
| 2 | 12 | 699 | 135 | 16 | 548 | 99 / 9 / 336 | 36 / 7 / 212 |
| 3 | 11 | 643 | 117 | 12 | 514 | 96 / 9 / 309 | 21 / 3 / 205 |
| 4 | 12 | 612 | 127 | 12 | 473 | 105 / 10 / 261 | 22 / 2 / 212 |

## Source A: YouTube comments (Hindi and Bengali)

The only source used for validation and test. Real comments, collected from the web through the official
**YouTube Data API v3** (not generated) with `scripts/collect_youtube.py`:

1. `search`: Hindi and Bengali queries from `configs/youtube_search.yaml` (Bengali also run with region BD),
   videos with at least 30 comments kept as candidates.
2. `screen`: candidates with fewer than 20% Hindi/Bengali sample comments (keyword rule) are dropped; the
   rest are screened for climate relevance, comment language and leaning; at most 3 videos per channel and
   35 per language.
3. `fetch`: up to 150 comments per video (top-level comments plus the replies returned with them); 9 Bengali
   school essay/paragraph lessons are capped at 50 because their comments are mostly thanks to the teacher.

No author names or channel IDs are stored; @handles become `@user` and e-mail addresses `<email>`.

### Cleaning, language filter and deduplication

`scripts/merge_and_dedup.py` turns the 6,224 fetched comments (64 videos) into
`data/interim/comments_clean.csv`. Counts are from `results/comment_cleaning.json`.

**Text processing**
- Text is cleaned with `terralens.preprocess.clean_text`; emojis are kept as `:name:` tokens.
- Language, script, token count and duplicate detection use the same text with emojis removed.
- Language (`terralens.language.detect_language`) is decided as follows:
  - Devanagari text is Hindi; Bengali script is Bengali.
  - Latin-script text is romanised Hindi or Bengali if it contains marker words from `ROMANISED_KEYWORDS`.
  - Forms of address (ji, bhai, dada, didi, ...) count as markers only when the comment has no English
    function words, so "Thanks Acharya ji" stays English.
  - A Hindi/Bengali tie is resolved by the video's language.
  - Other Latin-script text is English if it contains common English words, else "other".
- Each comment is removed by the first step that applies. Every removed row, with its reason (and, for
  duplicates, the id it duplicates and the similarity), is kept in `data/interim/comments_removed.csv`.

| Step | Removed | Remaining |
|---|---:|---:|
| empty: only links / @mentions | 10 | 6,214 |
| emoji_only: no letters | 354 | 5,860 |
| english | 1,264 | 4,596 |
| other_language | 493 | 4,103 |
| too_short: fewer than 3 word tokens | 236 | 3,867 |
| exact_dup: same normalised text, any video | 60 | 3,807 |
| near_dup: char 3-5-gram TF-IDF cosine > 0.9; 3 of the 9 across videos | 9 | 3,798 |

**What is kept:** 3,798 comments from all 64 videos, 339 of them from the 4 sceptic videos.

| Language | Native script | Latin (romanised) | Mixed scripts | Total |
|---|---:|---:|---:|---:|
| Hindi | 904 | 1,396 | 73 | 2,373 |
| Bengali | 1,112 | 276 | 37 | 1,425 |

Fewer than 5,000 comments remain, so no labelling sample was drawn (`comments_to_label.csv` is written only
above 5,000); all of `comments_clean.csv` goes to labelling.

### Labelling: two full annotators and an adjudicator

**Items.** `scripts/label_llm.py prepare` writes the shared item file `data/interim/labelling_items.csv`
with 3,981 items:
- the 3,798 cleaned comments;
- the 183 `other_language` comments with 3 or more tokens, marked `lang_uncertain = 1` (see the
  limitation below).

**Annotators** (all follow `annotation/guidelines.md`):

| Annotator | Model | Role | Input per request | Output |
|---|---|---|---|---|
| Claude | a separate Claude Sonnet session | full annotator | batches of 100, full guideline | label, confidence, tags |
| Gemini | `gemini-3.5-flash-lite` (free tier: 15 requests/min, 500/day) | full annotator | 25 comments, compact guideline (`annotation/prompts/compact_system.md`: rules + 10 examples) | label, confidence, tags |
| gpt-oss | `openai/gpt-oss-120b` on Groq (reasoning effort medium) | adjudicator only | 50 comments, compact guideline | label, confidence, tags |

- For `lang_uncertain` items every annotator also gives the language (`hi`, `bn` or `other`).
- Annotator, model and set are taken from the label file names and the run, not stored per record.
- English glosses are written only for the comments that go to human review (all 3-way splits and a random
  150, seed 42), by Gemini after aggregation (`scripts/label_llm.py gloss`).
- Claude relabelled the Hindi and Bengali gold translations from the translated text alone
  (`labels_claude_gold_translated.jsonl`). Its Hindi labels are scored. Its Bengali labels are identical to its
  Hindi labels on all 100 items (in both passes), so they are not an independent judgement of the Bengali text
  and are marked "not independent" instead of being scored.
- **Why gpt-oss is only an adjudicator.** On Groq's free tier (8,000 tokens/min, and a 200,000
  tokens/day limit that the docs list but may not apply to the free plan), it would need about 4 days for
  every comment. With reasoning effort `low` it labelled all 50 test comments None, so it runs at `medium`.

**Final label** (`scripts/aggregate_labels.py`):
- If Claude and Gemini agree, their label is final.
- If they disagree, gpt-oss decides when its label matches one of theirs.
- Otherwise it is a 3-way split (`review_flag = 1`) and is dropped.
- `lang_uncertain` items are kept only if at least 2 annotators say Hindi or Bengali.

**gpt-oss workload**, in priority order, until its daily limit:
1. the disagreements;
2. the 303 English gold rows;
3. a random sample of 300 comments (seed 42), for Fleiss' kappa across all three annotators.

**Gold check.** All annotators also label the human gold set (`data/external/climatestance_gold.csv`, 303
English Reddit comments). A stratified 100-row subset (59 Favour, 20 Against, 21 None) was translated
once into Hindi and Bengali; the translations were written by Claude Sonnet and are
cached in `data/interim/gold_translations.csv`. Accuracy and Macro F1 against the human labels are in
`results/llm_gold_check.json`. Agreement between the annotators is in `results/annotation_agreement.json`.
**Results** (from `results/annotation_agreement.json` and `results/llm_gold_check.json`):

*Agreement between Claude and Gemini* (3,856 kept items):

| | Overall | Hindi | Bengali | Bengali script | Devanagari | Latin | Mixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cohen's kappa | 0.717 | 0.699 | 0.735 | 0.738 | 0.712 | 0.670 | 0.756 |
| Agreement (%) | 88.7 | 86.3 | 92.7 | 92.5 | 85.0 | 88.2 | 89.1 |

*Final labels*
- Claude and Gemini agree on 3,421 items.
- Of the 435 disagreements, gpt-oss resolved 404; the 31 3-way splits are dropped (ids in
  `data/interim/dropped_splits.csv`; no human review was run).
- Fleiss' kappa (Claude, Gemini, gpt-oss) on the 300-comment sample: 0.784 (n = 294 kept). The sample is drawn
  from comments where Claude and Gemini agree, so this mostly measures gpt-oss against their consensus and is
  biased upward.
- 57 of the 183 `lang_uncertain` comments were kept (30 Bengali, 27 Hindi).

| Language | Favour | Against | None | Unlabelled (splits) |
|---|---:|---:|---:|---:|
| Hindi | 637 | 66 | 1,674 | 23 |
| Bengali | 177 | 34 | 1,237 | 8 |

*Gold check: each annotator against the human labels*

| Annotator | English, all 303 (acc / Macro F1) | English, the 100 translated | Hindi translation | Bengali translation |
|---|---|---|---|---|
| Claude | 0.710 / 0.637 | 0.800 / 0.750 | 0.730 / 0.695 | not independent (= its Hindi labels) |
| Gemini | 0.677 / 0.641 | 0.760 / 0.740 | 0.740 / 0.709 | 0.710 / 0.672 |
| gpt-oss | 0.683 / 0.608 | 0.710 / 0.637 | not run | not run |

ClimateStance counts policy opposition as Against and sarcasm as ambiguous, so these gold scores slightly
underestimate agreement with our guideline.

**Against is rare.** Against is only 100 of the 3,825 labelled comments (2.6%), consistent with only 4
sceptic videos.

**Limitation (romanised text).** The keyword rule cannot know every romanised spelling. 183 of the 493
"other_language" comments have 3 or more tokens. A manual look suggests many of them are romanised Hindi or
Bengali with unlisted spellings (e.g. "Modi chor he", "2 bochor por abar dekhlam"). These comments are in
`comments_removed.csv` and can be recovered later, for example by an LLM language check.

### Final file and splits

`scripts/make_source_a.py` writes `data/processed/source_a.csv` (id, text, label, lang, script, source =
`youtube`, video_id, tags): 3,825 comments from 64 videos (814 Favour, 100 Against, 2,911 None). The 31
3-way splits are dropped (ids in `data/interim/dropped_splits.csv`). `tags` is the union of the tags from the
annotators whose label equals the final label.

`scripts/make_splits.py` splits by video (StratifiedGroupKFold, 20 folds, stratified on label x language; 3
folds test, 3 val, 14 train). The seed also draws which folds go to test and val, because with 64 videos
sklearn's shuffle barely changes the folds. Seeds 42-61 were tried in order and the first where val and test
each have at least 12 Against and both languages was used: **seed 43** (`results/splits.json`).

| Split | Videos | Favour | Against | None | Total |
|---|---:|---:|---:|---:|---:|
| train | 43 | 584 | 60 | 2,121 | 2,765 |
| val | 11 | 74 | 19 | 429 | 522 |
| test | 10 | 156 | 21 | 361 | 538 |

Val has only 2 Bengali Favour comments and test only 4 Bengali Against, so per-language scores for Bengali on
val and test are noisy. Full statistics and figures: `reports/dataset_stats.md` (from
`scripts/dataset_stats.py`, numbers in `results/dataset_stats.json`).

## External English data (training only)

Built by `scripts/download_external.py` into `data/external/` (git-ignored). Counts below come from
`results/external_datasets.json`, written by the same script. None of this data goes into validation or
test. It is English and is meant as input for translation / romanisation (sources B and C) or direct
training. It must pass the near-duplicate check against val/test before use (rule 5).

Every file keeps the source label next to the TerraLens label: `source_dataset`, `original_id`,
`original_label`, `original_label_name`, `mapping_confidence` (`direct` / `approximate` / `uncertain`) and
`split` are added to the common `id, text, label, source, lang` columns. Rows that are not kept go to
`<name>_excluded.csv` with a `reason`; nothing is dropped silently.

| File | Rows kept | Favour | Against | None | Usable text | Licence / redistribution |
|---|---:|---:|---:|---:|---|---|
| `semeval_climate.csv` | 564 | 335 | 26 | 203 | yes | not recorded in `results/external_datasets.json`; see the task page |
| `gwsd.csv` | 2050 | 777 | 400 | 873 | yes | not recorded in `results/external_datasets.json`; see the GitHub repo |
| `climatestance_gold.csv` | 303 | 178 | 60 | 65 | yes; gold check set first, then training only | no licence; keep out of git |
| `climatestance_reddit_pseudo.csv` | 6208 | 6032 | 176 | 0 | yes, but labels unreliable | no licence; keep out of git |
| `climatestance_tweet_ids.csv` | 3777 | 2990 | 373 | 414 | **no** (IDs only) | no licence; IDs only |
| `kaggle_climate_sentiment.csv` | 38488 | 19644 | 3781 | 15063 | yes (mojibake repaired with ftfy) | © original authors; keep out of git |

Cross-dataset overlap (normalised exact text, reported, not removed):
- `kaggle_climate_sentiment` shares 5 texts with `climatestance_reddit_pseudo`, 1 with `climatestance_gold`
  and 1 with `gwsd`.
- `climatestance_gold` and `climatestance_reddit_pseudo` share 1 text.
- No other pair of files shares a text.

The gold check set was used only for the annotator check and, after it, as a small translated training source.

### ClimateStance / ClimateReddit (Vaid, Pant and Shrivastava, 2022)

- **Source:** GitHub `roopalv54/finegrained-climate-change-social-media` (the repo linked from the paper,
  `serendipity5497/...`, now redirects there), pinned to commit `fa1023b`. Paper: *Towards Fine-grained
  Classification of Climate Change related Social Media Text*, ACL 2022 Student Research Workshop.
- **What is in the repo:** (a) 3777 tweets from COP25 (1 to 14 Dec 2019) as **tweet IDs and labels only**,
  split 3021 / 378 / 378; (b) 329 Reddit comments labelled by two annotators; (c) 6262 Reddit comments
  with labels predicted by the authors' model. Reddit comments come from r/climate, r/climateskeptics,
  r/ClimateActionPlan and r/climatechange.
- **Stance target:** "climate change prevention". Favor = "expressions of opinion, action, concern against
  the climate change phenomenon"; Against = "expressions of distance, ignorance towards signs of climate
  change, extreme climates, and the opposition of climate change policies or actions taken by the governing
  bodies"; Ambiguous = "do not express any clear stance towards climate change. Tweets with sarcastic tones
  were also marked as ambiguous."
- **Label codes are not documented** in the repo or paper. The mapping 1 = favor, 0 = ambiguous,
  -1 = against was identified by matching code totals over the three tweet files (2990 / 414 / 373) to
  the class counts in the paper (Sec. 6.1), and checked by reading Reddit comments of each code.

| Source label | TerraLens | Confidence | Reason |
|---|---|---|---|
| `1` favor | Favour | direct | concern about climate change = treats it as a serious concern |
| `-1` against | Against | approximate | includes opposition to climate *policies*, which our guideline labels None when seriousness is not disputed |
| `0` ambiguous | None | approximate | sarcastic texts were put here; our guideline labels sarcasm by intended meaning (often Favour or Against) |

- **Counts before mapping (source codes):**
  - Reddit annotator 1: 1 = 185, 0 = 75, -1 = 69.
  - Reddit annotator 2: 1 = 190, 0 = 69, -1 = 70.
  - Pseudo-labelled Reddit: 1 = 6077, -1 = 185, 0 = 0.
  - Tweets: 1 = 2990, 0 = 414, -1 = 373.
- **Kept / excluded:**
  - `climatestance_gold`: the two annotators agree on 303 of 329 comments (92.1%). The 26 disagreements
    are in `climatestance_gold_excluded.csv` (`original_label` = `a1=..|a2=..`).
  - `climatestance_reddit_pseudo`: 54 exact duplicate texts are excluded; none had conflicting labels.
  - Tweet IDs: no duplicate IDs.
- **Do not use the pseudo labels as gold.** The model that produced them reaches stance F1 0.343 in the
  paper, it never predicts ambiguous, and it labels 2412 of the 2534 r/climateskeptics comments Favour. All
  rows carry `mapping_confidence = uncertain`. The texts can still be relabelled by our annotators.
- **Tweets have no text.** The authors released IDs only, "in accordance with the Twitter Terms of
  Service". Using them would need hydration through the paid X API, and deleted tweets are lost. The ID
  file is kept for completeness; it adds no training text.
- **Licence:** the repo has **no licence** (no LICENSE file, empty README; GitHub reports `license: null`),
  so all rights are reserved by default. Reddit comments are user content under Reddit's terms.
  **Not redistributed:** the data stays out of git; cite the paper when used. To rebuild:
  `python scripts/download_external.py --datasets climatestance`. The raw TSVs are cached in
  `data/external/climatestance_raw/`.

### Human gold check set for the LLM labellers (`climatestance_gold.csv`)

The 303 ClimateStance Reddit comments that both human annotators agreed on: Favour 178, Against 60,
None 65. By mapping confidence, 178 are `direct` and 125 `approximate`. They are kept apart, with
`split = gold_check`.

- **Purpose:** each LLM labeller (Gemini, Groq `gpt-oss-120b`, Claude) labels these comments with
  the TerraLens guideline twice: once in the original English, and once in Hindi and Bengali translation.
  We report each labeller's accuracy and Macro F1 against the human labels, in English and per
  translation language. This tells us how far to trust the LLM labels on the YouTube comments, and how much
  is lost when the text is not English.
- **Not in train, validation or test.** `terralens.data.load_all_external` refuses this file unless
  `allow_gold_check=True` is passed. After the annotator check, it may be added to **training** data only (never
  validation or test, which are real YouTube comments only).
- **Expected under-estimate.** The human labels follow ClimateStance, not our guideline:
  - ClimateStance counts **opposition to climate policy as Against**; our guideline says **None** when
    seriousness is not disputed.
  - ClimateStance puts sarcasm under Ambiguous; we label sarcasm by its intended meaning.

  A labeller that follows our guideline correctly will therefore disagree with some gold Against and None
  labels, so this check slightly **underestimates** agreement. Report scores on the 178 `direct` rows next
  to the full set, and read the remaining disagreements with that in mind.
- **Overlap:** one gold comment also appears in `kaggle_climate_sentiment` and one in
  `climatestance_reddit_pseudo` (see above).

### Twitter Climate Change Sentiment Dataset (Kaggle, Edward Qian)

Downloaded by hand from Kaggle (`edqian/twitter-climate-change-sentiment-dataset`, version 1, 2019-11-13)
as `data/external/twitter_sentiment_data.csv`. It has 43,943 rows with columns `sentiment, message,
tweetid`, no empty messages and no duplicate tweet IDs. The raw file is read, never changed.

- **Content:** 43,943 tweets about climate change, 27 Apr 2015 to 21 Feb 2018. Each tweet was labelled by
  3 reviewers, and only tweets all 3 agreed on were kept.
- **Not a sentiment dataset.** Despite its name, the classes describe *belief in man-made climate change*
  (a stance), not positive or negative sentiment. That target is close to ours but not the same.

| Source label | TerraLens | Confidence | Reason |
|---|---|---|---|
| `1` Pro: "supports the belief of man-made climate change" | Favour | approximate | belief in the human cause is close to, but not the same as, calling it a serious concern |
| `-1` Anti: "does not believe in man-made climate change" | Against | approximate | may deny the human cause rather than the seriousness |
| `0` Neutral: "neither supports nor refutes the belief of man-made climate change" | None | direct | no position |
| `2` News: "links to factual news about climate change" | None | uncertain | our guideline makes neutral facts None, but headlines about harms can imply Favour |

- **Counts before mapping (all 43,943 rows):** Pro 22,962, News 9,276, Neutral 7,715, Anti 3,990.
- **Excluded (5,455 rows, in `kaggle_climate_sentiment_excluded.csv`):**

  | Reason | Anti | Neutral | News | Pro | Total |
  |---|---:|---:|---:|---:|---:|
  | `duplicate_text`: same text and label as an earlier row (mostly retweets) | 198 | 352 | 1422 | 3191 | 5163 |
  | `duplicate_conflicting_labels`: same text, different labels, all copies dropped | 9 | 37 | 112 | 124 | 282 |
  | `empty_text`: only @mentions and links | 2 | 5 | 0 | 3 | 10 |

  Duplicates are found after `clean_text`, lower-casing and removing a leading "RT", so a retweet counts
  as a duplicate of the original tweet.
- **Counts after mapping (38,488 rows):**
  - Favour 19,644 (51.0%), all from Pro.
  - Against 3,781 (9.8%), all from Anti.
  - None 15,063 (39.1%): 7,321 Neutral and 7,742 News.
  - By confidence: 23,425 approximate, 7,742 uncertain (News), 7,321 direct.
- **Text quality:** the text is kept as published, including @handles, links and "RT" prefixes (54% of
  kept rows start with "RT").
- **Mojibake:** some rows contain UTF-8 that was decoded as cp1252 (e.g. an ellipsis shown as `â€¦`). The
  file on disk is left unchanged; `scripts/build_translation_set.py` repairs it with `ftfy` before translation:
  6,203 rows had mojibake before and 19 after (`results/translation_set.json`).

- **Licence:** the Kaggle licence field says "Data files © Original Authors", which is not an open licence.
  The file contains full tweet text with @handles. X/Twitter developer terms allow sharing tweet IDs, not
  text.
- **Attribution:** Edward Qian (Kaggle). The collection was funded by a Canada Foundation for Innovation JELF
  grant to Chris Bauch, University of Waterloo.
- **Not redistributed:** the data stays out of git.
- **To rebuild:**
  1. Sign in to Kaggle and download the dataset from
     https://www.kaggle.com/datasets/edqian/twitter-climate-change-sentiment-dataset
  2. Unzip it and put `twitter_sentiment_data.csv` in `data/external/`.
  3. Run `python scripts/download_external.py --datasets kaggle`.

  Alternatively, install `kaggle`, configure `~/.kaggle/kaggle.json` (or `KAGGLE_USERNAME` / `KAGGLE_KEY`
  in `.env`) and run step 3. The raw file is never overwritten; the output is written to
  `kaggle_climate_sentiment.csv`.

### SemEval-2016 climate and GWSD

Both target (almost) the TerraLens claim, so all rows are `mapping_confidence = direct`.
- SemEval-2016 Task 6 "Climate Change is a Real Concern": FAVOR / AGAINST / NONE map to
  Favour / Against / None.
- GWSD: the argmax of the agree / disagree / neutral annotator scores maps to Favour / Against / None;
  250 attention-check rows without scores are dropped.

- SemEval-2016 Task 6 (Mohammad et al., 2016): <https://aclanthology.org/S16-1003/>; obtained through TweetEval
  (Barbieri et al., 2020).
- GWSD (Luo, Card and Jurafsky, 2020): <https://aclanthology.org/2020.findings-emnlp.296/>.

Their licences are not recorded in `results/external_datasets.json`; the text is not redistributed (it stays
out of git), and both papers are cited.

## Source B: cross-lingual augmentation by translation (training only)

Following the course instructor's suggestion to add external datasets such as GWSD and to translate English data
into Hindi and Bengali, English stance data was machine-translated (`results/translation_set.json`):

- **English datasets used** (rows selected for translation): Kaggle Twitter Climate Change Sentiment 5,673,
  GWSD 1,993, ClimateStance Reddit 173, SemEval-2016 climate 78, ClimateStance gold set 74. Label mappings are in
  the sections above.
- **Selection** (`scripts/build_translation_set.py`, seed 42): rows with 6 to 60 tokens, up to 3,000 rows per
  language, Against oversampled; each English sentence is translated into one language only. Kaggle mojibake was
  repaired with ftfy first.
- **Translation** (`scripts/translate.py`): IndicTrans2 en-indic distilled 200M (ungated mirror
  `naklitechie/indictrans2-en-indic-dist-200M`, pinned to a reviewed commit) with IndicTransToolkit pre- and
  post-processing, on a GPU in a separate environment (transformers 4.46.3).
- **Rows:** 7,991 in total. Hindi: Favour 895, Against 2,138, None 962. Bengali: Favour 902, Against 2,158,
  None 936.
- **Checks:** labels are carried over from the English source through the documented mapping (`direct`,
  `approximate` or `uncertain` per source); the near-duplicate check against all held-out sets dropped 0 rows.
- **How it entered training:** only through the data recipes R1 to R5 (`configs/cv_mmbert_r*.yaml`, compared with
  the R0 control under 5-fold video-grouped CV; `docs/TRAINING.md`), and in the earlier fixed-split experiment E3.
  Its measured effect is reported in `reports/cv_results.md`.
- **Measured effect (Stage A CV, mmBERT-base, pooled out-of-fold, 3,287 comments):** the recipes add Source B
  together with romanised (C) and synthetic (D) rows, so the CV measures the extra data as a whole, not Source B
  alone. Selection score R0 0.577; R1 0.610, R2 0.589, R3 0.611, R4 0.639, R5 0.642. Macro F1 R0 0.601 vs R5 0.637;
  Against F1 R0 0.263 vs R5 0.373; balanced-prior Macro F1 R0 0.553 vs R5 0.648, so most of the gain is on the
  balanced-prior score. R1 beat R0 and R5 beat R1 in 4 of 5 folds; the paired video-bootstrap 95% CIs of the
  selection score for these steps do not exclude 0 (R5 vs R1 Macro F1: +0.048, CI [0.001, 0.091]). R5 was selected (`results/cv/selection_stage_a.json`).

## Source C: romanised copies (training only)

`scripts/transliterate.py` (seed 42, stratified by label) romanises a fraction of the native-script Source A
**train** rows and of Source B with a rule-based romaniser (casual spelling, inherent-vowel deletion). Validation
and test rows are never read. 3,053 rows; script = latin. Class counts are not recorded in a results file.

## Source D: synthetic comments and the challenge set

`scripts/synth_hard_cases.py` (`results/synthetic_data.json`, seed 42). Both sets were generated with Generative
AI (gemini-3.5-flash-lite), then labelled independently by Claude Sonnet and gemini-3.5-flash-lite with the
guideline; only items where both agree are kept, with the agreed label.

| Set | Generated | Kept | Kappa (Claude vs Gemini) | Favour / Against / None | Phenomena | Hindi / Bengali | Use |
|---|---:|---:|---:|---|---|---|---|
| D synthetic | 600 | 470 (78.3%) | 0.6728 | 106 / 177 / 187 | negation 135, implicit 100, sarcasm 91, code-mixed 74, romanised 70 | 254 / 216 | training only |
| Challenge | 300 | 217 (72.3%) | 0.5834 | 58 / 55 / 104 | negation 70, implicit 60, topic-not-target 49, sarcasm 38 | 116 / 101 | evaluation only |

## Noisy test copy (evaluation only)

`scripts/perturb.py` (seed 42) copies the 538 test comments with character noise of the kind seen on YouTube
(vowel drops, doubled letters, swapped neighbours) and romanises part of the native-script comments. Labels are
unchanged. It measures robustness only; it is never used for training or selection.

## Known limitations

- **Few sceptic videos.** In the video screening of 2026-11-18 (`data/interim/candidate_videos.csv`), only
  4 of the 64 kept videos (6%) have a sceptic leaning, against a target of at least 15%. 19 of the kept
  videos were found by the sceptic-leaning search queries, but most of them are mainstream news or
  explainers. Sceptic Hindi and Bengali videos with enough comments were hard to find, so the Against class
  is likely to be small; some Against comments may still come from sceptical comments under news videos.
  This was accepted without an extra search.
- **Screening used the earlier keyword list.** The rule-based language check in the video screening ran
  before ten romanised words were added to `ROMANISED_KEYWORDS` in `scripts/collect_youtube.py` (valo, vaiya,
  bhaiya, bahut, achha, accha, nai, hoy, theke, ar). With the new list, 7 more candidates would pass the 20%
  pre-filter and 2 videos dropped for low Hindi/Bengali share would pass the rule. They were not re-screened;
  the 64 kept videos were left unchanged, and the `rule_indic_share` values in
  `data/interim/candidate_videos.csv` come from the earlier list. Later the list moved to
  `src/terralens/language.py` and was extended further (shared by both scripts); the screening was not
  re-run with it.
