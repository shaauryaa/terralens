"""TerraLens web app: a FastAPI backend and a small static frontend, for a Hugging Face Docker Space.

The model is loaded once at start-up, in a background thread, from the environment variable ``TERRALENS_MODEL`` (a
local folder or a Hub repo id; several comma-separated for an ensemble). The page and ``/api/health`` answer while it
loads; ``/api/health`` reports ``"ready": true`` only after loading. The device is chosen automatically (CUDA when a
GPU is visible, where a QLoRA model loads in 4-bit; else CPU), or forced with ``TERRALENS_DEVICE``; CPU threads come
from ``TERRALENS_THREADS`` (default: every core).

Hybrid system: when ``GEMINI_API_KEY`` and/or ``GROQ_API_KEY`` are set (Space secrets), file jobs combine the local
model with an LLM vote by a fixed rule (0.7 x local probabilities + 0.3 x one-hot LLM label, see
``terralens.llm_api``); rows the LLM does not answer keep the local label, so the local model is the fallback.
Classify (one comment) always uses the local model only.

Every prediction goes through ``terralens.serving``, which uses the same code as ``python -m terralens.predict``, so
the downloaded ``output_<group_id>.csv`` is identical to the command-line file and passes the same Id checks.

Endpoints:
    GET  /                          the web page (static/index.html)
    GET  /api/health                status (loading / ok / error), ready, model name, device, version, labels,
                                    llm ("available" / "not configured")
    GET  /api/model                 model card summary (training data, recorded metrics)
    POST /api/classify              JSON {"text": "...", "explain": true} -> label, probabilities, word importances
    POST /api/predict-file          multipart: file (input.csv or .xlsx with columns Id, text), group_id (default
                                    11) -> 202 and a job: {"job_id", "status", "rows_total", ...}. The file is
                                    checked at once (a bad file gets 400); prediction runs in the background, one
                                    job at a time
    GET  /api/jobs/{job_id}         status (queued / running / done / error), rows_done, rows_total, eta_seconds,
                                    jobs_ahead, summary when done
    GET  /api/jobs/{job_id}/download   output_<group_id>.csv when the job is done
    POST /api/predict-file-sync     small files only (at most 50 rows): output_<group_id>.csv in the response; the
                                    summary is in the X-TerraLens-Summary header
    GET  /docs                      interactive API documentation

Run locally:
    TERRALENS_MODEL=outputs/models/tiny/e3_best_plus_bcd_dryrun64 uvicorn app.main:app --app-dir deploy/space --port 7860
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

try:
    import terralens  # noqa: F401  (installed, or copied next to app/ by scripts/build_space.py)
except ImportError:  # running from the repository: deploy/space/app/main.py -> src/
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from terralens import LABELS, __version__
from terralens.serving import (MAX_ROWS, MAX_UPLOAD_BYTES, JobQueue, RequestError, classify, model_info,
                               model_reference_list, predict_upload, serving_device, set_cpu_threads)

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
# The architecture figure: copied into static/ by build_space.py; in the repository it lives in docs/figures/.
FIGURE_CANDIDATES = [STATIC_DIR / "architecture.png", APP_DIR.parents[2] / "docs" / "figures" / "architecture.png"]
SUMMARY_HEADER = "X-TerraLens-Summary"
SYNC_MAX_ROWS = 50


class ClassifyRequest(BaseModel):
    text: str
    explain: bool = True


def load_from_env(device: str) -> object:
    from terralens.inference import load_predictor

    refs = model_reference_list(os.environ.get("TERRALENS_MODEL"))
    batch = int(os.environ.get("TERRALENS_BATCH_SIZE", "32"))
    return load_predictor(refs, device=device, batch_size=batch)


def create_app(predictor=None, max_rows: int = MAX_ROWS, sync_max_rows: int = SYNC_MAX_ROWS,
               jobs_dir: str | Path | None = None, llm="env") -> FastAPI:
    """Build the app. Pass ``predictor`` to skip loading from ``TERRALENS_MODEL`` (tests).

    ``llm``: an LLM client for the hybrid vote on file jobs, None for the local model only, or "env" (default):
    read the keys from the environment (``client_from_env``) when the model comes from ``TERRALENS_MODEL``, and
    no LLM when a ``predictor`` is passed in.
    """
    if llm == "env":
        from terralens.llm_api import client_from_env

        llm = client_from_env() if predictor is None else None
    state = {"predictor": predictor, "error": None, "load_seconds": None, "device": None, "threads": None}
    loaded = threading.Event()
    if predictor is not None:
        loaded.set()
    lock = threading.Lock()  # classify and the small synchronous route: one at a time

    def load() -> None:
        t0 = time.time()
        try:
            state["threads"] = set_cpu_threads()
            state["device"] = serving_device()
            state["predictor"] = load_from_env(state["device"])
        except Exception as e:  # keep serving the page and /api/health so the problem is visible
            state["error"] = f"{type(e).__name__}: {e}"
        state["load_seconds"] = round(time.time() - t0, 1)
        loaded.set()

    def job_predictor():
        loaded.wait()
        if state["predictor"] is None:
            raise RuntimeError("the model is not loaded: " + (state["error"] or "unknown error"))
        return state["predictor"]

    jobs = JobQueue(job_predictor, max_rows=max_rows, root=jobs_dir, llm=llm)

    @asynccontextmanager
    async def lifespan(_app):
        if not loaded.is_set():  # warm start: begin loading now, not on the first request
            threading.Thread(target=load, name="terralens-load", daemon=True).start()
        yield

    app = FastAPI(title="TerraLens API", version=__version__, lifespan=lifespan,
                  description="Stance of Hindi and Bengali comments toward the claim \"Climate change and global "
                              "warming is a serious concern.\" Labels: Favour, Against, None.")
    app.state.jobs, app.state.loaded = jobs, loaded

    def ready():
        if not loaded.is_set():
            raise HTTPException(503, detail="The model is still loading; try again in a minute")
        if state["predictor"] is None:
            raise HTTPException(503, detail="The model is not loaded: " + (state["error"] or "unknown error"))
        return state["predictor"]

    @app.get("/api/health")
    def health():
        p = state["predictor"]
        status = "loading" if not loaded.is_set() else ("ok" if p is not None else "error")
        body = {"status": status, "ready": status == "ok", "model": getattr(p, "name", None),
                "device": state["device"] or str(getattr(p, "device", "")) or None, "cpu_threads": state["threads"],
                "version": __version__, "labels": list(LABELS), "max_rows": max_rows,
                "sync_max_rows": sync_max_rows, "load_seconds": state["load_seconds"], "error": state["error"],
                "has_figure": any(f.is_file() for f in FIGURE_CANDIDATES),
                "llm": "available" if llm is not None else "not configured",
                "llm_providers": llm.describe() if llm is not None else []}
        return JSONResponse(body, status_code=200 if status == "ok" else 503)

    @app.get("/api/model")
    def model():
        return model_info(ready())

    @app.post("/api/classify")
    def classify_text(req: ClassifyRequest):
        p = ready()
        try:
            with lock:
                return classify(p, req.text, explain=req.explain)
        except RequestError as e:
            raise HTTPException(400, detail=str(e)) from e

    @app.post("/api/predict-file", status_code=202)
    def predict_file(file: UploadFile = File(..., description="input.csv or .xlsx with the columns Id and text"),
                     group_id: int = Form(11)):
        ready()
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        try:
            job = jobs.submit(data, file.filename, group_id=group_id)
        except RequestError as e:
            raise HTTPException(400, detail=str(e)) from e
        return JSONResponse(job, status_code=202, headers={"Location": f"/api/jobs/{job['job_id']}"})

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str):
        job = jobs.status(job_id)
        if job is None:
            raise HTTPException(404, detail="no such job (finished jobs are kept for 6 hours)")
        return job

    @app.get("/api/jobs/{job_id}/download")
    def job_download(job_id: str):
        job = jobs.status(job_id)
        if job is None:
            raise HTTPException(404, detail="no such job (finished jobs are kept for 6 hours)")
        out = jobs.output(job_id)
        if out is None:
            detail = job["error"] if job["status"] == "error" else f"the job is {job['status']}, not done yet"
            raise HTTPException(409, detail=detail)
        headers = {SUMMARY_HEADER: json.dumps(job["summary"], ensure_ascii=True)}
        return FileResponse(out, media_type="text/csv; charset=utf-8", filename=out.name, headers=headers)

    @app.post("/api/predict-file-sync")
    def predict_file_sync(file: UploadFile = File(..., description="input.csv or .xlsx, at most 50 rows"),
                          group_id: int = Form(11)):
        p = ready()
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        work = Path(tempfile.mkdtemp(prefix="terralens_"))
        try:
            with lock:
                out, summary = predict_upload(p, data, file.filename, group_id=group_id, work_dir=work,
                                              max_rows=min(sync_max_rows, max_rows))
            content = out.read_bytes()
        except RequestError as e:
            msg = str(e)
            if "accepts at most" in msg:
                msg += "; for larger files use POST /api/predict-file (background job)"
            raise HTTPException(400, detail=msg) from e
        finally:
            shutil.rmtree(work, ignore_errors=True)
        headers = {"Content-Disposition": f'attachment; filename="{summary["file"]}"',
                   SUMMARY_HEADER: json.dumps(summary, ensure_ascii=True)}
        return Response(content, media_type="text/csv; charset=utf-8", headers=headers)

    @app.get("/architecture.png", include_in_schema=False)
    def architecture():
        for f in FIGURE_CANDIDATES:
            if f.is_file():
                return FileResponse(f, media_type="image/png")
        raise HTTPException(404, detail="architecture figure not added yet")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
