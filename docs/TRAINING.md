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
pip install -r requirements-gpu.txt         # GPU (Colab / Kaggle T4): adds peft and bitsandbytes for QLoRA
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

| Config | Recipe |
|---|---|
| `configs/cv_mmbert_r0.yaml` | R0: Source A only (control) |
| `configs/cv_mmbert_r1.yaml` | R1: at most 1,500 extra rows, mix 25 Favour / 10 Against / 65 None |
| `configs/cv_mmbert_r2.yaml` | R2: at most 600 extra Against rows (GWSD, SemEval, ClimateStance, synthetic first) |
| `configs/cv_mmbert_r3.yaml` | R3: all extra data, loss weight 0.3 per non-YouTube row, class weights from Source A |
| `configs/cv_mmbert_r4.yaml` | R4: 1 epoch on the extra data only, then Source A only |
| `configs/cv_mmbert_r5.yaml` | R5: all extra data except the Kaggle "Anti" tweets |

## 4. CV runs on Kaggle

Print the launch list with the exact push commands and current estimates:

```bash
python scripts/kaggle_jobs.py plan          # same as python scripts/cv_plan.py
```

Launch in this order (one kernel each; a kernel stops starting new commands after 11.5 h, so its outputs are
always saved):

| # | Job | What | GPU time (estimated) |
|---|---|---|---|
| 0 | `kaggle_jobs.py dataset` | refresh the private data set | none |
| 1 | `cv-a` | Stage A: mmBERT-base, R0–R5, 5 folds each | ~230 min (worst ~270) |
| 2 | `cv-c` | Stage C: Qwen3-8B prompted, 0-shot and 5-shot, OOF for all 3,287 comments | ~80 min |
| 3 | `cv-b-r0` | Stage B: QLoRA Qwen3-4B, R0, max_length 192, up to 2 epochs | ~215 min |
| 4 | `cv-b-r<K>` | Stage B: QLoRA with the best Stage-A recipe | 250–935 min, by recipe (R3 needs 2 kernels) |
| opt | `cv-a-opt` | IndicBERT v2 and XLM-R large with the best recipe | ~50–185 min |
| opt | `cv-c-gemma` | Gemma 3 12B 0-shot | ~210 min |

`cv-c` does not depend on Stage A and can run alongside it. `cv-b-r<K>` needs the Stage-A choice (step 5). If
Stage B would exceed 10 GPU hours, push it with `--folds 0 1 2` (3 of the 5 folds; comparisons then use the
common comments and need 3 of 3 fold wins).

After each job:

```bash
python scripts/kaggle_jobs.py status --name cv-a
python scripts/kaggle_jobs.py fetch --name cv-a     # results/cv/*.json, results/predictions/cv/*.csv (+ model folders)
```

One fold by hand (Colab or a local GPU):

```bash
python -m terralens.models.encoder --config configs/cv_mmbert_r1.yaml --fold 0
python -m terralens.models.encoder --config configs/cv_qlora.yaml --recipe-from configs/cv_mmbert_r1.yaml --fold 0
python -m terralens.models.llm_prompt --config configs/cv_qwen3_8b_5shot.yaml --cv-folds data/splits/cv_folds.csv
```

## 5. Aggregate, compare, ensemble (CPU)

```bash
# Stage A: choose the data recipe
python scripts/aggregate_cv.py --exp-id cv_mmbert_r0 cv_mmbert_r1 cv_mmbert_r2 cv_mmbert_r3 cv_mmbert_r4 cv_mmbert_r5 --select --group stage_a
python scripts/kaggle_jobs.py plan                  # now prints the Stage B command for the chosen recipe

# ensembles of 2 or 3 members (mean, and weights chosen by nested CV over folds)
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

```bash
# (a) train on train + val, score the untouched test split ONCE -> results/final_test_check.json
python scripts/final_fit.py --config configs/cv_mmbert_r<K>.yaml --mode test-check

# (b) train on ALL 3,825 labelled comments with the same epochs, save the model with its model_card.json
python scripts/final_fit.py --config configs/cv_mmbert_r<K>.yaml --mode all --save-model-dir outputs/models
```

For QLoRA, add `--config configs/cv_qlora.yaml --recipe-from configs/cv_mmbert_r<K>.yaml`; fractional epochs such
as 1.5 are allowed. Estimated time on a T4 per mode: mmBERT 5–15 min; QLoRA about 1 h (R0) to 3.5 h (R3), by recipe.
On Kaggle, run the final fit as a job and fetch the model folder:

```bash
python scripts/kaggle_jobs.py push --name final --cmd "python scripts/final_fit.py --config configs/cv_mmbert_r<K>.yaml --mode test-check" --cmd "python scripts/final_fit.py --config configs/cv_mmbert_r<K>.yaml --mode all --save-model-dir outputs/models"
python scripts/kaggle_jobs.py fetch --name final    # -> outputs/models/cv_mmbert_r<K>/
```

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
