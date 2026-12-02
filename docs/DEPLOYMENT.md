# Deployment: hosted web app and API

TerraLens is hosted as a **Hugging Face Docker Space** (free CPU basic: 2 vCPU, 16 GB RAM). The Space runs one
FastAPI app (`deploy/space/app/main.py`) that serves both

- a web page (`/`): classify one comment with probabilities and influential words, or upload `input.csv` / `.xlsx`
  and download `output_<group id>.csv`; and
- a REST API, documented at `/docs`:
  - `GET /api/health`: `status` is `loading`, `ok` or `error`; `ready` is true only once the model is loaded;
    also the model name and the device (`cpu` or `cuda`).
  - `GET /api/model`, `POST /api/classify`.
  - `POST /api/predict-file` (file + `group_id`, default 11): the file is checked at once (a bad file gets 400
    with the reason) and queued as a **background job**; the answer (202) carries the `job_id`.
    `GET /api/jobs/<job_id>` gives `status` (queued / running / done / error), `rows_done`, `rows_total`,
    `eta_seconds` and `jobs_ahead`; `GET /api/jobs/<job_id>/download` returns `output_<group_id>.csv` once done.
    Jobs run one at a time, in arrival order; finished jobs are kept for 6 hours. The web page does all of this
    itself: it shows a progress bar with rows done and the time left, and a download button at the end. It keeps
    polling while the tab is open and picks the job up again after a reload.
  - `POST /api/predict-file-sync`: the old synchronous route, for small files only (at most 50 rows); the file
    comes back in the response.

The model loads **at start-up** in a background thread (warm), not on the first request. The page and
`/api/health` answer while it loads; prediction requests get 503 "still loading" until it is ready. The device is
chosen automatically: CUDA when a GPU is visible (a QLoRA model then loads in 4-bit), else CPU. `TERRALENS_DEVICE`
(`cpu` / `cuda`) forces it, and `TERRALENS_THREADS` sets the torch CPU threads (default: every core).

Every prediction goes through `terralens.serving`, which calls the same `predict_texts` and `run_file` as
`python -m terralens.predict`. The web file is therefore byte-identical to the command-line file and passes the same
checks (header `Id,label`, every Id in input order including duplicates and odd Ids, labels Favour/Against/None).
The model weights live in a separate Hub model repo; the Space loads them at startup from the Space variable
`TERRALENS_MODEL` (one repo id, or several comma-separated for an ensemble). No secrets are stored in the Space.

## Steps (in order)

1. Create a Hugging Face account and a **write** token (Settings → Access Tokens).
2. Log in on the laptop: `hf auth login` (the token is stored locally, never passed on the command line).
3. Push the final model folder to a model repo:
   ```
   python scripts/push_to_hub.py --model-dir outputs/models/<final_model> --repo-id USER/terralens-model --dry-run
   python scripts/push_to_hub.py --model-dir outputs/models/<final_model> --repo-id USER/terralens-model
   ```
   A private model repo also works if the Space has an `HF_TOKEN` secret with read access; a public repo is simpler.
4. Build and push the Space:
   ```
   python scripts/build_space.py --out outputs/space                       # build only; inspect the folder
   python scripts/build_space.py --out outputs/space --model-id USER/terralens-model --push --space-id USER/terralens
   ```
   This creates the Space (SDK docker), sets `TERRALENS_MODEL`, and uploads `Dockerfile`, `requirements.txt`,
   `app/` and the needed `terralens/` modules. The first build takes several minutes (CPU torch download).
5. Check it end to end (also wakes it up):
   ```
   python scripts/check_space.py --space USER/terralens --input outputs/mock/input.csv \
       --local-model outputs/models/<final_model>
   ```
   It calls health, classify and the predict-file job flow (submit, poll, download), checks the returned file like
   the command line does, compares its
   labels with a local run of the same model (0 differences expected) and writes `outputs/space_check/check_report.json`.

## Before the presentation

Free Spaces sleep after a period without visits. Open the Space and run `check_space.py` **at least one hour before**
the presentation; the script waits up to 10 minutes for a sleeping Space to start.

## Local run (no Docker)

```
TERRALENS_MODEL=outputs/models/<model> uvicorn app.main:app --app-dir deploy/space --port 7860
```
Open http://127.0.0.1:7860. With Docker: `docker build -t terralens outputs/space` and
`docker run -p 7860:7860 -e TERRALENS_MODEL=USER/terralens-model terralens`.

## Limits

- Web uploads: at most 5,000 rows and 20 MB; comments at most 5,000 characters. Larger files: use the command line.
- One file job runs at a time (the 2 CPUs are shared); later files wait in the queue. Because the browser only
  polls short status requests, a long job never hits a request timeout.
- Word importances are leave-one-word-out occlusion on the predicted class (first 60 words), an explanation aid only.

## Hybrid: fine-tuned model + LLM vote (optional)

When the Space has the secret `GEMINI_API_KEY` (and/or `GROQ_API_KEY` as the fallback provider), file jobs use the
hybrid rule in `src/terralens/llm_api.py`: the fine-tuned model labels every row first, then the LLM labels the rows
in batches of 20 with the labelling prompt, and the two are combined as 0.7 x model probabilities + 0.3 x one-hot LLM
label (rule fixed in advance, not tuned on test). Rows the LLM does not answer (rate limit, outage, bad answer, the
80-request budget or the time budget `TERRALENS_LLM_MAX_SECONDS`, default 360 s) keep the model's label, so the
fine-tuned model alone is the automatic fallback. `output_11.csv` stays `Id,label`; the job summary reports how many
rows used the LLM. `/api/health` shows `"llm": "available"` or `"not configured"`; `TERRALENS_LLM=off` disables it.
Single-comment classification always uses the fine-tuned model only.

1. Space settings -> Variables and secrets -> New secret: `GEMINI_API_KEY` (and `GROQ_API_KEY`). Never commit or
   paste keys anywhere else.
2. Restart the Space and check `/api/health`.

Dependency risk: free-tier limits or an API outage reduce the vote to fewer rows (down to none); the file is still
produced in time by the fine-tuned model. The measured effect on the test split is in `results/hybrid_test_check.json`
(`python scripts/hybrid_test_check.py`, run once); Gemini also labelled the data, so its numbers are optimistic.

## Which model is hosted

An mmBERT-sized encoder runs on the free CPU Space at roughly 4 minutes per 1,000 comments (estimated from laptop
CPU runs; measure with `check_space.py`). A Qwen3-4B QLoRA model is far too slow there (estimated about 3 hours per
1,000 comments). If the selected final system is QLoRA (or an ensemble containing it), the options are:

1. host the best encoder or encoder ensemble on the free Space, and produce the submission file with the GPU path
   below; or
2. a paid GPU Space.

The model that is hosted and the model that produced `output_11.csv` must be the same, or the difference must be
stated in the README and the paper.

## Backup plans

a. **Laptop CPU:** `python -m terralens.predict --input input.csv --model outputs/models/<final_model> --group-id 11
   --out-dir .` (mmBERT: about 4 minutes per 1,000 comments on the laptop).

b. **Kaggle GPU:** the generic job in `scripts/kaggle_jobs.py` can run the predict command on a file bundled into the
   kernel and return the output through `fetch` (results/predictions/** is copied back). Not tested yet:
   ```
   python scripts/kaggle_jobs.py push --name predict-hidden --include outputs/hidden/input.csv \
       --cmd "python -m terralens.predict --input outputs/hidden/input.csv --model USER/terralens-model --group-id 11 --out-dir results/predictions/hidden"
   python scripts/kaggle_jobs.py status --name predict-hidden
   python scripts/kaggle_jobs.py fetch --name predict-hidden --no-models
   ```
   The model must be readable from Kaggle (a public Hub repo, or a model folder in a Kaggle dataset).
