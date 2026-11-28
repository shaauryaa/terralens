# TerraLens: Stance Detection on Climate Change in Hindi & Bengali YouTube Comments

Shaurya Nigam (S24CSEU0497) · Nakshatra Bhateja (S24CSEU1245) · GitHub: [https://github.com/shaauryaa/terralens](https://github.com/shaauryaa/terralens)

CSET 346 Natural Language Processing · Round 2 Progress Report

<!-- Every number below comes from results/*.json, reports/results.md or reports/dataset_stats.md.
     The PDF is built from this file by scripts/build_report.py; figures by scripts/make_report_figures.py. -->

## 1. Dataset

Task: mark a comment's stance toward *"Climate change and global warming is a serious concern"* as **Favour**,
**Against** or **None**. **Real YouTube comments** are used as they are similar to the hidden test set: native-script,
romanised (Latin letters) and code-mixed (with English) text.

We collected **6,224 comments from 64 Hindi and Bengali climate videos**. After cleaning and labelling, the dataset has
**3,825 comments: 814 Favour, 100 Against, 2,911 None** (Hindi 2,377, Bengali 1,448). There are **1,710** comments that are
romanised and **109** mixed-script.

The split is **grouped by video**: all comments of a video are in one split, and a model cannot memorise a
video's topic: **train 2,765 / validation 522 / test 538** comments from 43 / 11 / 10 videos.

![Class distribution](figures/report_class_dist.png "w=4.15") ![Script mix](figures/report_script_mix.png "w=2.95")

*Figure 1. Against is the smallest class in every language and split; about half of the comments are not in native script.*

Two LLMs (**Claude**, **Gemini**) independently labelled each comment using a **10-rule guideline**, and
**gpt-oss-120b** resolved their disagreements; agreement is **88.7% (Cohen's kappa 0.717)**, and **31** unresolved
comments were dropped. The annotators achieve **Macro F1 0.64–0.71** on human-labelled data, including Hindi translations.

**Data sources.** We gathered our comments using the **YouTube Data API v3**
([developers.google.com/youtube/v3](https://developers.google.com/youtube/v3)); we publish their comment and video IDs, labels
and splits. Only **these comments** are used for validation and test. The four English stance sets were translated into Hindi
and Bengali using **IndicTrans2** ([github.com/AI4Bharat/IndicTrans2](https://github.com/AI4Bharat/IndicTrans2)) for **training only**.

| Source (texts used) | Link |
|---|---|
| **TerraLens-YT**, ours (3,825, all splits) | [github.com/shaauryaa/terralens/tree/main/data/release](https://github.com/shaauryaa/terralens/tree/main/data/release) |
| Kaggle Twitter climate sentiment (5,673) | [kaggle.com/datasets/edqian/twitter-climate-change-sentiment-dataset](https://www.kaggle.com/datasets/edqian/twitter-climate-change-sentiment-dataset) |
| GWSD, news sentences (1,993) | [github.com/yiweiluo/GWStance](https://github.com/yiweiluo/GWStance) |
| ClimateStance, Reddit (247; 303 gold check) | [github.com/roopalv54/finegrained-climate-change-social-media](https://github.com/roopalv54/finegrained-climate-change-social-media) |
| SemEval-2016 Task 6, tweets (78) | [aclanthology.org/S16-1003](https://aclanthology.org/S16-1003/) |

## 2. Methodology & implementation

![Pipeline](figures/report_pipeline.png "w=7.1")

*Figure 2. Pipeline. Extra data (translated, romanised, synthetic) is train only; validation and test are real comments only.*

| Model family | What it is | Why we chose it |
|---|---|---|
| **E0** Majority | Always predicts None | The floor every model must beat |
| **E1** Prompted LLMs | Qwen3-8B, Gemma 3 12B; zero- and 5-shot | No training; tests general LLMs |
| **E2** Encoders | XLM-R, MuRIL, IndicBERT v2, mmBERT | Fast; multilingual, Indic and newest models |
| **E3** Encoder + data | mmBERT + translated, romanised, synthetic | Does more non-YouTube data help? |
| **E4** QLoRA | Qwen3-4B, adapters on a 4-bit model | LLM knowledge + our labels; fits one T4 |

**Class-weighted cross-entropy** (mistakes on rare classes cost more) is used for all trained models. Epochs, thresholds and
the best model are selected on **validation only**; test is scored once.

**Implementation:** Python package + **26 scripts**, **12 YAML configs** (11 experiments + YouTube search), **Kaggle T4
GPU**, tables and figures generated from the results, **226 automated tests**, one JSON result per run.

## 3. Results & analysis

**11 systems** compared across **4 model families**. **Best system (chosen on validation): QLoRA Qwen3-4B, test Macro F1
0.678, 2.5× the majority floor (0.268).**

**Macro F1** (0 to 1) is the average of the three classes' F1, so rare Against counts equally; brackets indicate the **95% CI**.

| Exp | System | Val Macro F1 | Test Macro F1 [95% CI] | Test Against F1 |
|---|---|---:|---:|---:|
| E0 | Majority class (floor) | 0.301 | 0.268 [0.258, 0.277] | 0.000 |
| E1 | Gemma 3 12B, zero-shot (best E1 on validation) | 0.583 | 0.672 [0.606, 0.728] | 0.423 |
| E2 | XLM-R base | 0.471 | 0.484 [0.456, 0.508] | 0.000 |
| E2 | MuRIL base | 0.512 | 0.446 [0.417, 0.477] | 0.000 |
| E2 | IndicBERT v2 | 0.605 | 0.574 [0.510, 0.636] | 0.238 |
| E2 | mmBERT base | 0.661 | 0.631 [0.564, 0.695] | 0.318 |
| E3 | mmBERT + all extra data (best E3) | 0.674 | 0.561 [0.504, 0.626] | 0.143 |
| **E4** | **QLoRA Qwen3-4B** | **0.687** | **0.678 [0.598, 0.742]** | **0.419** |

![Test Macro F1 per system](figures/report_results.png "w=3.45") ![E4 confusion matrix](figures/report_confusion.png "w=2.8")

*Figure 3. Left: every model beats the floor, and the LLM-based systems are highest. Right: most E4 errors confuse Favour and None.*

- **Newest models win.** The newest encoder is the best one: **mmBERT**, whereas **XLM-R** and **MuRIL** never predict Against.
- **LLMs are the best overall.** **E4** leads on validation and test; **three of four prompted LLMs** outperform every encoder on test (not on validation).
- **Extra data helped validation, but not test.** mmBERT (3 seeds): validation **0.628 → 0.665**, test **0.630 → 0.587**;
  translated tweets, news and Reddit text are different from YouTube comments.
- **Error analysis:** most E4 errors are **Favour vs None** (35 and 38 test comments); the most common causes among
  **40 validation errors** are **blame/politics talk**, **climate talk without a stance** and **generic agreement**.
- **Robustness:** a retrained E4 run loses little on a **noisy copy of test** (0.686 → 0.677) and does well on **217 generated hard comments** (Figure 4).

![E4 robustness](figures/report_robustness.png "w=5.6")

*Figure 4. Noise costs E4 little; implicit stance is the hardest challenge slice.*

## 4. Challenges

| Challenge | What we did |
|---|---|
| **Against is rare** in all splits | Class-weighted loss; Against F1 reported with its CI; 177 synthetic Against comments |
| **No native-speaker annotators** | Written guideline, two LLM annotators plus an adjudicator; agreement and gold check measured |
| **Romanised, mixed-script, noisy** text | Multilingual models; romanised training copies; a noisy test copy |

## 5. Future work before the final evaluation

- A **native-speaker check of 150 labels** to measure label noise.
- **XLM-R large** and more encoder tuning (learning rate, epochs) to close the gap to E4.
- An **ensemble** of QLoRA, the best encoder and the best prompted LLM.
- **Saved models** that can be used with a `predict` command to write the prediction file for the hidden test set.
- **5-fold video-grouped cross-validation** for model selection, because a validation set with only 19 Against comments makes selection noisy.

## 6. Team contributions

| Member | Contribution |
|---|---|
| **Shaurya Nigam** (S24CSEU0497) | Data collection, labelling pipeline, model implementation and training, evaluation, report |
| **Nakshatra Bhateja** (S24CSEU1245) | Data collection, dataset and model research, report |

