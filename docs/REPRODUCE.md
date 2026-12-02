# Reproduce the data and the fixed-split experiments

Every step from collecting comments to the earlier fixed-split results table (E0 to E4). The cross-validation
study, model selection and the final model are in [TRAINING.md](TRAINING.md); every script with its input and
output files is in [CODE_FLOW.md](CODE_FLOW.md).

Python 3.10+. CPU steps run on a laptop; GPU steps need one T4 (Kaggle or Colab).
For a quick check without data or a GPU, run the [live demo](../DEMO.md) first.

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .   # GPU machine: pip install -r requirements-gpu.txt
pytest
```

API keys go in a git-ignored `.env`: `YOUTUBE_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`, and
`KAGGLE_USERNAME` + `KAGGLE_API_TOKEN` for Kaggle runs. Every script has `--help` and a `--limit N` dry run.

```bash
# 1. Source A: collect, clean, label, aggregate, split
python scripts/collect_youtube.py search
python scripts/collect_youtube.py screen
python scripts/collect_youtube.py fetch
python scripts/merge_and_dedup.py
python scripts/label_llm.py prepare
python scripts/label_llm.py run --annotator gemini --set gold
python scripts/label_llm.py run --annotator gemini --set main
#    Claude (Sonnet) labels the same items in a separate session (annotation/prompts/claude_session.md)
python scripts/label_llm.py validate --annotator claude
python scripts/label_llm.py adjudicate
python scripts/aggregate_labels.py
python scripts/make_source_a.py
python scripts/make_splits.py
python scripts/dataset_stats.py
python scripts/make_release.py                    # data/release/: ids and labels, no text

# 2. Training-only and evaluation-only data
python scripts/download_external.py
python scripts/build_translation_set.py
python scripts/translate.py                       # GPU (trust_remote_code: run on Kaggle/Colab)
python scripts/transliterate.py
python scripts/synth_hard_cases.py generate --set synthetic --n 600
python scripts/synth_hard_cases.py generate --set challenge --n 300
python scripts/synth_hard_cases.py label --set synthetic
python scripts/synth_hard_cases.py label --set challenge
python scripts/write_claude_labels.py --set synthetic --file <claude labels>   # same for --set challenge
python scripts/synth_hard_cases.py finalise
python scripts/perturb.py
python scripts/near_dup_check.py

# 3. Experiments
python scripts/run_majority.py                                                  # E0, CPU
python scripts/make_data_zip.py                                                 # data bundle for Colab
python scripts/kaggle_jobs.py dataset                                           # or the private Kaggle dataset
#    on the GPU (notebooks/02_train_gpu_colab.ipynb, or kaggle_jobs.py push --cmd "...", then fetch):
python -m terralens.models.llm_prompt --config configs/e1_qwen3_8b_0shot.yaml   # and the other e1_*.yaml
python -m terralens.models.encoder --config configs/e2_mmbert.yaml              # and the other e2_*.yaml
python -m terralens.models.encoder --config configs/e3_best_plus_b.yaml
python -m terralens.models.encoder --config configs/e3_best_plus_bcd.yaml
python legacy/run_final.py --candidates configs/e2_xlmr.yaml configs/e2_muril.yaml configs/e2_indicbertv2.yaml \
    configs/e2_mmbert.yaml configs/e3_best_plus_b.yaml configs/e3_best_plus_bcd.yaml   # fixed-split era: best by val + seeds + E4
python -m terralens.models.encoder --config configs/e2_mmbert.yaml --seed 43    # and --seed 44 (seed table)
python -m terralens.models.encoder --config configs/e4_qlora.yaml --exp-suffix _robust \
    --extra-eval challenge=data/challenge/challenge.csv test_noisy=data/processed/test_noisy.csv

# 4. Analysis and reports
python -m terralens.robustness results/e3_best_plus_bcd_robust.json results/e3_best_plus_bcd_s43.json \
    results/e3_best_plus_bcd_s44.json --out results/robustness_e3_best_plus_bcd.json
python -m terralens.robustness results/e4_qlora_robust.json --out results/robustness_e4_qlora.json
python scripts/error_analysis.py sample
python scripts/error_analysis.py notebook
python scripts/error_analysis.py summary
python scripts/make_results_table.py
python scripts/plot_results.py
python scripts/make_report_figures.py      # progress-report figures
python scripts/build_report.py             # reports/progress_report.pdf (2 A4 pages)
```
