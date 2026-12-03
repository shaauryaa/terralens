# Deployment: hosted web app and API

TerraLens is hosted on **Azure Container Apps**: https://terralens.calmsky-df6b11bb.uaenorth.azurecontainerapps.io
(see "Azure Container Apps" below). The container is the folder built by `scripts/build_space.py`, first written for a
Hugging Face Docker Space (free CPU basic: 2 vCPU, 16 GB RAM); Hugging Face Docker Spaces now need a PRO account, so
the Space steps below are kept for reference only. The container runs one FastAPI app (`deploy/space/app/main.py`)
that serves both

- a web page (`/`): classify one comment with probabilities and influential words, or upload `input.csv` / `.xlsx`
  and download `output_11.csv` (the page always sends group 11; the API's `group_id` defaults to 11); and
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

## Hugging Face Space steps (reference only: Docker Spaces now need PRO)

The hosted model is `outputs/models/cv_mmbert_r5` (mmBERT-base, recipe R5, seed 42, trained on all labelled data by
the Kaggle job `final-mmbert-r5`; card in `model_card.json`). Replace `USER` below with the Hugging Face user name.

1. Create a Hugging Face account and a **write** token (Settings → Access Tokens).
2. Log in on the laptop: `hf auth login` (the token is stored locally, never passed on the command line).
3. Push the model folder to a public model repo (about 1.2 GB; check the file list with the dry run first):
   ```
   python scripts/push_to_hub.py --model-dir outputs/models/cv_mmbert_r5 --repo-id USER/terralens-mmbert-r5 --dry-run
   python scripts/push_to_hub.py --model-dir outputs/models/cv_mmbert_r5 --repo-id USER/terralens-mmbert-r5
   ```
   The dry run lists 6 files: `README.md` (Hub page with the CV and test-check numbers), `config.json`,
   `model.safetensors`, `model_card.json`, `tokenizer.json`, `tokenizer_config.json`. A private model repo also
   works if the Space has an `HF_TOKEN` secret with read access; a public repo is simpler.
4. Build and push the Space:
   ```
   python scripts/build_space.py --out outputs/space                       # build only; inspect the folder
   python scripts/build_space.py --out outputs/space --model-id USER/terralens-mmbert-r5 --push --space-id USER/terralens
   ```
   This creates the Space (SDK docker, free CPU basic), sets the variable `TERRALENS_MODEL`, and uploads
   `Dockerfile`, `README.md`, `requirements.txt`, `app/` and the needed `terralens/` modules (18 files). The
   Dockerfile sets `TERRALENS_THREADS=2` (the free tier's 2 vCPU). The first build takes several minutes (CPU torch
   download); the first start then downloads the model from the Hub.
5. Optional, the LLM vote: add the secret `GEMINI_API_KEY` (and `GROQ_API_KEY`) in the Space settings (see "Hybrid"
   below) and restart the Space. Without keys the Space runs the fine-tuned model alone.
6. Check it end to end (also wakes it up):
   ```
   python scripts/check_space.py --space USER/terralens --input outputs/mock/input.csv \
       --local-model outputs/models/cv_mmbert_r5
   ```
   It calls health, classify and the predict-file job flow (submit, poll, download), checks the returned file like
   the command line does, compares its labels with a local run of the same model and writes
   `outputs/space_check/check_report.json`. Without LLM keys, 0 label differences are expected; with the LLM vote
   switched on, some labels differ by design (the vote changes them), so check the Id checks and the job summary
   instead. The time it reports is the first real measurement of objective O7 on the hosted app.
7. Put the Space link in the README (section "2. Hosted demo").

The same Space folder was run locally before upload (`uvicorn` from `outputs/space`, `TERRALENS_MODEL` pointing to
`outputs/models/cv_mmbert_r5`, 2 threads, LLM off) and `check_space.py --url http://127.0.0.1:7860 --limit 100
--local-model outputs/models/cv_mmbert_r5` passed with 0 label differences.

## Azure Container Apps

The hosted app runs on the Azure for Students subscription (resource group `terralens-rg`, app `terralens`,
environment `terralens-env`, Consumption profile, 2 vCPU and 4 GiB, exactly one replica so it never sleeps). The model
is downloaded at start-up from the public Hub repo `shaauryaa/terralens-mmbert-r5`; no key is stored in the image.
`az` is the Azure CLI (on Windows, if it is not on PATH:
`"C:\Program Files\Microsoft SDKs\Azure\CLI2\wbin\az.cmd"`).

1. Log in and prepare the subscription (once):
   ```
   az login
   az account show
   az provider register --namespace Microsoft.App --wait
   az provider register --namespace Microsoft.OperationalInsights --wait
   az provider register --namespace Microsoft.ContainerRegistry --wait
   az extension add --name containerapp --upgrade
   ```
2. Region. The student subscription has an "Allowed resource deployment regions" policy (koreacentral, eastasia,
   uaenorth, malaysiawest, indiasouthcentral when this was set up; check with
   `az policy assignment list --query "[].parameters.listOfAllowedLocations.value"`). Central India is refused and
   Container Apps is not offered in India South Central, so the app runs in **uaenorth**, the nearest allowed region
   with Container Apps. The resource group itself was created in centralindia (it only holds metadata):
   ```
   az group create --name terralens-rg --location centralindia
   ```
3. Build the folder: `python scripts/build_space.py --out outputs/space`.
4. Create the environment, Log Analytics workspace and registry with
   `az containerapp up --name terralens --resource-group terralens-rg --location uaenorth --source outputs/space
   --ingress external --target-port 7860 --env-vars TERRALENS_MODEL=shaauryaa/terralens-mmbert-r5 TERRALENS_THREADS=2`.
   On this subscription the cloud build then stops with `TasksOperationsNotAllowed` (ACR Tasks are not allowed), but
   the environment `terralens-env` and the Basic registry it created are kept. Build and push the image locally
   instead (Docker Desktop running; `REGISTRY` is the registry name from `az acr list -g terralens-rg -o table`):
   ```
   docker build --platform linux/amd64 -t REGISTRY.azurecr.io/terralens:v1 outputs/space
   az acr login --name REGISTRY
   docker push REGISTRY.azurecr.io/terralens:v1
   ```
5. Create the app from the image. The environment is an "express" environment, which does not accept managed-identity
   registry login, so the registry's admin user is passed (read into shell variables, never printed). PowerShell:
   ```
   $u = az acr credential show -n REGISTRY --query username -o tsv
   $p = az acr credential show -n REGISTRY --query "passwords[0].value" -o tsv
   az containerapp create --name terralens --resource-group terralens-rg --environment terralens-env `
       --image REGISTRY.azurecr.io/terralens:v1 --registry-server REGISTRY.azurecr.io `
       --registry-username $u --registry-password $p --ingress external --target-port 7860 `
       --env-vars TERRALENS_MODEL=shaauryaa/terralens-mmbert-r5 TERRALENS_THREADS=2 `
       --cpu 2 --memory 4Gi --min-replicas 1 --max-replicas 1
   ```
   To change size or scale later:
   `az containerapp update -n terralens -g terralens-rg --cpu 2 --memory 4Gi --min-replicas 1 --max-replicas 1`.
6. URL and check:
   ```
   az containerapp show -n terralens -g terralens-rg --query properties.configuration.ingress.fqdn -o tsv
   python scripts/check_space.py --url https://<fqdn> --input outputs/mock/input.csv \
       --local-model outputs/models/cv_mmbert_r5 --out-dir outputs/space_check_azure
   ```
   Wait until `https://<fqdn>/api/health` shows `"ready": true` first (the model loads in about half a minute).
7. Optional, the LLM vote. The keys are stored as Container Apps secrets and passed as environment variables; type
   them yourself, never commit or log them:
   ```
   az containerapp secret set -n terralens -g terralens-rg --secrets gemini-key=PASTE_GEMINI_KEY groq-key=PASTE_GROQ_KEY
   az containerapp update -n terralens -g terralens-rg --set-env-vars GEMINI_API_KEY=secretref:gemini-key GROQ_API_KEY=secretref:groq-key
   ```
   With the vote on, `/api/health` shows `"llm": "available"`, and `check_space.py` reports label differences by design.
8. Updating the code: rebuild the folder, build and push a new tag (`:v2`), then
   `az containerapp update -n terralens -g terralens-rg --image REGISTRY.azurecr.io/terralens:v2`.

**Cost** (Azure list prices, estimated, not billed figures). One always-on replica of 2 vCPU and 4 GiB on the
Consumption plan is billed every second it runs, at a lower rate while idle; after the monthly free grant
(180,000 vCPU-seconds, 360,000 GiB-seconds) this is roughly 45 USD a month mostly idle and up to about 150 USD a month
if it were busy all the time, plus about 5 USD a month for the Basic registry and a little for Log Analytics. Against
the 100 USD student credit, scale to zero when the app is not needed
(`az containerapp update -n terralens -g terralens-rg --min-replicas 0`; the first request then waits for a cold
start and the model download) and delete everything after the course with `az group delete -n terralens-rg`.

## Before the presentation

The Azure app keeps one replica running, so it does not sleep; run `check_space.py --url https://<fqdn>` before the
presentation anyway. If it was scaled to zero, set `--min-replicas 1` again **at least one hour before**. (A free
Hugging Face Space would sleep after a period without visits; the script waits up to 10 minutes for it to start.)

## Local run (no Docker)

```
TERRALENS_MODEL=outputs/models/<model> uvicorn app.main:app --app-dir deploy/space --port 7860
```
Open http://127.0.0.1:7860. With Docker: `docker build -t terralens outputs/space` and
`docker run -p 7860:7860 -e TERRALENS_MODEL=USER/terralens-mmbert-r5 terralens`.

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

Hosted: `cv_mmbert_r5`, seed 42 only, plus the optional LLM vote. It is the best of the models that meet O7 on the
free CPU tier:

- Laptop CPU limited to 2 threads, 1,000 adversarial mock rows: 181.4 s on the command line and 182.3 s through the
  app's file job, every Id kept in order (`results/delivery_check_cv_mmbert_r5_t2.json`). The hosted Space is not
  measured yet (step 6 measures it).
- A 3-seed average (seeds 42, 43, 44) would take about 3 x 182 s, over the 8-minute margin, so it is not hosted.
- The cross-validation winner, the mmBERT + QLoRA Qwen3-4B ensemble (`results/cv/selection_final.json`), is not
  hostable on the free CPU: QLoRA alone is estimated at about 141 minutes per 1,000 rows on 2 threads
  (`results/qlora_cpu_estimate.json`).
- With the LLM vote on, the Gemini requests come after the model pass; the request budget (80) and time budget
  (`TERRALENS_LLM_MAX_SECONDS`, 360 s) cap the extra time, and rows without an answer keep the model's label.

The hosted model and the model that produced `output_11.csv` must be the same, or the difference must be stated in
the README and the paper.

## Backup plans

a. **Laptop CPU:** `python -m terralens.predict --input input.csv --model outputs/models/<final_model> --group-id 11
   --out-dir .` (mmBERT: about 4 minutes per 1,000 comments on the laptop).

b. **Kaggle GPU:** the generic job in `scripts/kaggle_jobs.py` can run the predict command on a file bundled into the
   kernel and return the output through `fetch` (results/predictions/** is copied back). Not tested yet:
   ```
   python scripts/kaggle_jobs.py push --name predict-hidden --include outputs/hidden/input.csv \
       --cmd "python -m terralens.predict --input outputs/hidden/input.csv --model USER/terralens-mmbert-r5 --group-id 11 --out-dir results/predictions/hidden"
   python scripts/kaggle_jobs.py status --name predict-hidden
   python scripts/kaggle_jobs.py fetch --name predict-hidden --no-models
   ```
   The model must be readable from Kaggle (a public Hub repo, or a model folder in a Kaggle dataset).
