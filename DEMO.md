# Live demo

A short demo of TerraLens on a laptop CPU, with **no GPU, no API keys and no downloads**. It runs the same command
that writes the submission file, `python -m terralens.predict`, on a 20-row sample, and rebuilds the results table
from the committed result files.

## Run it

Windows (PowerShell, from the repo root):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\demo.ps1
```

Linux, macOS or Git Bash:

```bash
bash scripts/demo.sh
```

Both wrappers switch Hugging Face to offline mode (`HF_HUB_OFFLINE=1`) and run `scripts/demo.py` with the
project's `.venv` Python if it exists. Options: `--model PATH` (a saved model folder or Hub repo id),
`--limit N` (predict only the first N sample rows), `--skip-tests` (steps 1 to 3 only).

## What it shows

| Step | What happens | Where the numbers come from |
|---|---|---|
| 1. Dataset | Prints the total, per-class, per-language and per-split counts of the labelled YouTube comments | `results/dataset_stats.json` |
| 2. Predict | Runs `python -m terralens.predict --input data/sample/sample_input.csv --model <model> --group-id 11` into a temporary folder, prints Id, label and text for each row, and checks that the Ids came back unchanged and in order | the saved model |
| 3. Results | Rebuilds `reports/results.md` and `reports/figures/results_macro_f1.png` from the result files and prints the main table | `results/*.json` |
| 4. Tests | Runs `pytest -q` | `tests/` |

The model for step 2 is `--model` if given, else `$TERRALENS_MODEL`, else a saved model folder in `outputs/models/`
that has a `model_card.json` (the final model first, then the cross-validation safety-net model). Model weights are
not in git: download the final model (see `docs/DEPLOYMENT.md`) or train it (see `docs/TRAINING.md`). Without a saved
model, step 2 prints `SKIPPED: ...` and the demo carries on.

`data/sample/sample_input.csv` holds 20 short comments written by hand for the demo (10 Hindi, 10 Bengali; native
script, romanised and code-mixed), including the Ids `003` and `abc-11` to show that Ids are kept exactly as given.
They are not dataset comments and have no gold labels, so step 2 shows that the command works; it is not an
evaluation. Held-out scores are in `reports/results.md` and `reports/cv_results.md`.

Step 3 rewrites the two report files with the same content, so the repository stays unchanged after the demo, and
step 2 never writes over a real `output_11.csv`.

## The same thing by hand

```bash
python -m terralens.predict --input data/sample/sample_input.csv --model outputs/models/<model> --group-id 11 --out-dir outputs/demo
```

This writes `outputs/demo/output_11.csv` with the columns `Id,label`, one row per input row in the input order.
