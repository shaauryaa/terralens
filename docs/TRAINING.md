# Training, model selection and the final model

How to rebuild the cross-validation folds, run every CV stage, choose the final configuration, check it once on
test and train the model that makes the hidden-set predictions. All commands run from the repository root.

GPU times are **estimated** (`results/cv/launch_plan.json`, written by `scripts/cv_plan.py` from measured speeds
in `results/e2_mmbert.json`, `results/e4_qlora.json` and `results/diagnostics.json`). Nothing in this file is a
result.

## 1. Principles

- **Selection never uses test.** Models and data recipes are compared by 5-fold cross-validation (CV) on the
  train + val pool: 3,287 comments from 54 videos. The test split (538 comments, 10 videos) is used once, to check
  the final configuration.
- **Folds are grouped by video.** All comments of a video are in the same fold, because comments under one video
  are correlated. Confidence intervals resample videos, not comments.
- **The hidden class mix is unknown.** A configuration is scored by the **selection score**: the mean of the pooled
  out-of-fold (OOF) Macro F1 and the Macro F1 after resampling the OOF predictions to a 33/33/33 class mix.
- **Small gains do not count.** A candidate beats another only if its selection score is higher by at least 0.01
  **and** either the video-bootstrap 95% CI of the paired difference excludes 0 or it wins in at least 4 of 5 folds.
  Otherwise the simpler or cheaper candidate is kept (`terralens.cv`).
- **No logit offsets** anywhere in the final system.

## 2. Setup

```bash
pip install -e . -r requirements.txt        # laptop (CPU): data, folds, aggregation, prediction
pip install -r requirements-gpu.txt         # GPU (Kaggle / Colab T4): torch, transformers, peft, bitsandbytes
```

The private data set (`data/processed/*.csv`, split files) is described in `data/DATASHEET.md`. Kaggle jobs
read it from a private Kaggle data set. Credentials go in `.env` (`KAGGLE_USERNAME`, `KAGGLE_API_TOKEN`), which
is never committed.

## 3. Folds and data recipes (CPU, minutes)

```bash
python scripts/make_cv_folds.py             # data/splits/cv_folds.csv + results/cv_folds.json (already done; fixed)
python scripts/recipe_stats.py              # results/cv/recipe_stats.json: training rows and class mix per recipe and fold
python scripts/token_lengths.py             # results/token_lengths.json: why QLoRA uses max_length 192
```

`make_cv_folds.py` refuses to overwrite the existing folds without `--force`. The seed is the first one in 42–61
that gives every fold both languages, at least 10 Against comments and a Bengali video with Against.

Data recipes are YAML options (see `src/terralens/recipes.py`). Every recipe runs the same leakage guards: romanised
copies of comments outside the training folds are dropped, as are rows that match or near-duplicate a held-out
comment.

| Config | Recipe | Class weights from |
|---|---|---|
| `configs/cv_mmbert_r0.yaml` | R0: Source A only (control) | Source A |
| `configs/cv_mmbert_r1.yaml` | R1: at most 1,500 extra rows, mix 25 Favour / 10 Against / 65 None | Source A |
| `configs/cv_mmbert_r2.yaml` | R2: at most 600 extra Against rows | Source A |
| `configs/cv_mmbert_r3.yaml` | R3: all extra data, loss weight 0.3 per non-YouTube row | Source A |
| `configs/cv_mmbert_r4.yaml` | R4: 1 epoch on the extra data only, then Source A only | Source A (main stage) |
| `configs/cv_mmbert_r5.yaml` | R5: all extra data except the Kaggle "Anti" tweets | all training rows |

R1–R4 keep R0's class weights, so they differ from R0 only in the data. R5 uses weights over all rows on purpose:
its extra Against share is moderate (11% of training rows), so those weights stay close to its data. R1 and R2 draw
their capped rows in tiers: GWSD, SemEval, ClimateStance and synthetic first, then romanised copies of training-fold
comments, the Kaggle tweets last. The class weights per recipe and fold are in `results/cv/recipe_stats.json`.

## 4. GPU jobs on Kaggle

Every job is pushed exactly as planned with `push-plan`; the plan (`python scripts/kaggle_jobs.py plan`) prints the
same list with the current estimates and writes `results/cv/launch_plan.json`. Jobs that depend on a CV result read
it from `results/cv/selection_*.json` and refuse to run before it exists, so no command needs editing.

| # | Step (run in this order) | GPU time (estimated) |
|---|---|---|
| 0 | `python scripts/kaggle_jobs.py dataset --message "cv folds"` (required: uploads the current data and folds) | none |
| 1 | Stage 0, safety-net model: `python scripts/kaggle_jobs.py push-plan --job stage0-safety`, then `python scripts/kaggle_jobs.py fetch --name stage0-safety` | ~10 min |
| 2 | Stage A, mmBERT R0–R5, 5 folds: `python scripts/kaggle_jobs.py push-plan --job cv-a`, then `fetch --name cv-a` | ~230 min (worst ~270) |
| 3 | Stage C, Qwen3-8B 0-shot and 5-shot: `python scripts/kaggle_jobs.py push-plan --job cv-c`, then `fetch --name cv-c` (can run alongside Stage A if two GPU sessions are allowed) | ~80 min |
| 4 | Stage B, QLoRA R0, 5 folds: `python scripts/kaggle_jobs.py push-plan --job cv-b-r0`, then `fetch --name cv-b-r0` | ~215 min |
| 5 | `python scripts/aggregate_cv.py --exp-id cv_mmbert_r0 cv_mmbert_r1 cv_mmbert_r2 cv_mmbert_r3 cv_mmbert_r4 cv_mmbert_r5 --select --group stage_a`, then `python scripts/kaggle_jobs.py push-plan --job cv-b-best`, then `fetch --name cv-b-best` | 150–240 min |
| 6 | `python scripts/aggregate_cv.py --all --select --group final`, then `python scripts/kaggle_jobs.py push-plan --job final` (test check, then the final fit with `--save-model-dir outputs/models`), then `fetch --name final` | ~10 min (mmBERT) to ~180 min (QLoRA) |

Total: about 950 GPU minutes if QLoRA is selected, about 780 if mmBERT is.

**Stage 0** trains mmBERT R0 on all 3,825 labelled comments for 3 epochs (the best epoch of `results/e2_mmbert.json`),
saved as `outputs/models/cv_mmbert_r0_safetynet`. Its model card marks it as a safety-net model, not the selected
final model. It lets hosting and prediction be built while CV runs.

**Stage B budget rule.** A QLoRA recipe may use at most 240 GPU minutes. If 5 folds are estimated above that, the plan
uses folds 0–2; if that is still too long, the recipe's extra rows are capped (`--extra-max-rows`, a stratified sample
by label × source_dataset, seed 42) to the largest cap that fits. The cap is stored in the run's JSON and model card,
and the final fit of that system uses the same cap. Current plan: R0 5 folds; R1, R2 3 folds; R3, R5 3 folds with
2,850 extra rows; R4 3 folds with 5,750. Comparisons with 3-fold runs use the common comments and need 3 of 3 fold wins.

A kernel stops starting new commands after 11.5 h, so its outputs are always saved. `fetch` copies
`results/cv/*.json`, `results/predictions/cv/*.csv` and any model folder into `outputs/models/`.

One fold by hand (Colab or a local GPU):

```bash
python -m terralens.models.encoder --config configs/cv_mmbert_r1.yaml --fold 0
python -m terralens.models.encoder --config configs/cv_qlora.yaml --recipe-from configs/cv_mmbert_r3.yaml --extra-max-rows 2850 --fold 0
python -m terralens.models.llm_prompt --config configs/cv_qwen3_8b_5shot.yaml --cv-folds data/splits/cv_folds.csv
```

## 5. Aggregate, compare, ensemble (CPU)

```bash
# Stage A: choose the data recipe
python scripts/aggregate_cv.py --exp-id cv_mmbert_r0 cv_mmbert_r1 cv_mmbert_r2 cv_mmbert_r3 cv_mmbert_r4 cv_mmbert_r5 --select --group stage_a
python scripts/kaggle_jobs.py push-plan --job cv-b-best   # Stage B with the chosen recipe

# optional ensembles of 2 or 3 members (mean, and weights chosen by nested CV over folds);
# <K> = the recipe chosen in results/cv/selection_stage_a.json ("chosen")
python scripts/ensemble_cv.py --members cv_mmbert_r<K> cv_qlora_r<K> --name ens_mmbert_qlora
python scripts/ensemble_cv.py --members cv_mmbert_r<K> cv_qlora_r<K> cv_qwen3_8b_5shot --name ens3

# final choice among every candidate
python scripts/aggregate_cv.py --exp-id cv_mmbert_r<K> cv_qlora_r0 cv_qlora_r<K> cv_qwen3_8b_5shot ens_mmbert_qlora_nested ens3_nested --select --group final
```

Outputs: `results/cv/<exp_id>_summary.json` per run, `results/cv/selection_<group>.json`, and `reports/cv_results.md`,
the generated table (pooled OOF Macro F1, Against F1 and accuracy with video CIs; per-fold mean ± sd;
per-language and per-script scores; median best epoch; train/validation loss gap; balanced-prior score; selection
score; each selection step with its reason).

## 6. Test check, then the final model

Use the chosen configuration, with the median best epoch from its CV summary (read automatically):

The `final` job of section 4 runs both steps on Kaggle. By hand:

```bash
# (a) train on train + val, score the untouched test split ONCE -> results/final_test_check.json
#     (also the challenge set, the noisy test copy and the balanced-prior Macro F1)
python scripts/final_fit.py --config configs/cv_mmbert_r<K>.yaml --mode test-check

# (b) train on ALL 3,825 labelled comments with the same epochs, save the model with its model_card.json
python scripts/final_fit.py --config configs/cv_mmbert_r<K>.yaml --mode all --save-model-dir outputs/models
```

For QLoRA, use `--config configs/cv_qlora.yaml --recipe-from configs/cv_mmbert_r<K>.yaml`, plus `--extra-max-rows N`
if its CV run was capped; fractional epochs such as 1.5 are allowed. Estimated time on a T4 for both modes: mmBERT
about 10 min, QLoRA up to about 3 h (the `final` job computes the exact flags from the CV summary).
The test check is the only test scoring of the final system, and the script refuses to overwrite it. The model
trained in mode (b) has seen every labelled comment, so its card reports the CV and test-check numbers.

## 7. Predict

```bash
python -m terralens.predict --input input.csv --model outputs/models/cv_mmbert_r<K> --group-id 11
```

For an ensemble, pass `--model` once per member, or one folder holding `ensemble.json` with the nested-CV deploy
weights from `results/cv/ens*_nested_fold*.json`.

## 8. Dry runs (CPU, tiny models, nothing written to `results/`)

```bash
python -m terralens.models.encoder --config configs/cv_mmbert_r4.yaml --fold 0 --limit 32 --model hf-internal-testing/tiny-random-bert
python -m terralens.models.encoder --config configs/cv_qlora.yaml --fold 0 --limit 24 --model hf-internal-testing/tiny-random-LlamaForCausalLM
python -m terralens.models.llm_prompt --config configs/cv_qwen3_8b_5shot.yaml --cv-folds data/splits/cv_folds.csv --limit 6 --model hf-internal-testing/tiny-random-LlamaForCausalLM --no-4bit
python scripts/aggregate_cv.py --all --limit 50
python scripts/final_fit.py --config configs/cv_mmbert_r1.yaml --mode all --epochs 1 --limit 32 --model hf-internal-testing/tiny-random-bert --save-model-dir outputs/dryrun/models
```

Dry-run outputs go to `outputs/dryrun/` (not tracked by git).
