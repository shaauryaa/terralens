"""TerraLens web app: a FastAPI backend and a small static frontend, for a Hugging Face Docker Space.

The model is loaded once at startup from the environment variable ``TERRALENS_MODEL`` (a local folder or a Hub
repo id; several comma-separated for an ensemble). Every prediction goes through ``terralens.serving``, which uses
the same code as ``python -m terralens.predict``, so the downloaded ``output_<group_id>.csv`` is identical to the
command-line file and passes the same Id checks.

Endpoints:
    GET  /                  the web page (static/index.html)
    GET  /api/health        status, model name, package version, labels
    GET  /api/model         model card summary (training data, recorded metrics)
    POST /api/classify      JSON {"text": "...", "explain": true} -> label, probabilities, word importances
    POST /api/predict-file  multipart: file (input.csv or .xlsx with columns Id, text), group_id (default 11)
                            -> output_<group_id>.csv as a download; the summary is in the X-TerraLens-Summary header
    GET  /docs              interactive API documentation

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
from terralens.serving import (MAX_ROWS, MAX_UPLOAD_BYTES, RequestError, classify, model_info, model_reference_list,
                               predict_upload, set_cpu_threads)

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
# The architecture figure: copied into static/ by build_space.py; in the repository it lives in docs/figures/.
FIGURE_CANDIDATES = [STATIC_DIR / "architecture.png", APP_DIR.parents[2] / "docs" / "figures" / "architecture.png"]
SUMMARY_HEADER = "X-TerraLens-Summary"


class ClassifyRequest(BaseModel):
    text: str
    explain: bool = True


def load_from_env() -> object:
    from terralens.inference import load_predictor

    refs = model_reference_list(os.environ.get("TERRALENS_MODEL"))
    batch = int(os.environ.get("TERRALENS_BATCH_SIZE", "32"))
    return load_predictor(refs, device="cpu", batch_size=batch)


def create_app(predictor=None, max_rows: int = MAX_ROWS) -> FastAPI:
    """Build the app. Pass ``predictor`` to skip loading from ``TERRALENS_MODEL`` (tests)."""
    state = {"predictor": predictor, "error": None, "load_seconds": None, "max_rows": max_rows}
    lock = threading.Lock()  # one prediction at a time: the CPU is shared, parallel runs only slow each other

    @asynccontextmanager
    async def lifespan(_app):
        if state["predictor"] is None:
            t0 = time.time()
            try:
                set_cpu_threads()
                state["predictor"] = load_from_env()
            except Exception as e:  # keep serving the page and /api/health so the problem is visible
                state["error"] = f"{type(e).__name__}: {e}"
            state["load_seconds"] = round(time.time() - t0, 1)
        yield

    app = FastAPI(title="TerraLens API", version=__version__, lifespan=lifespan,
                  description="Stance of Hindi and Bengali comments toward the claim \"Climate change and global "
                              "warming is a serious concern.\" Labels: Favour, Against, None.")

    def ready():
        if state["predictor"] is None:
            raise HTTPException(503, detail="The model is not loaded: " + (state["error"] or "still starting"))
        return state["predictor"]

    @app.get("/api/health")
    def health():
        p = state["predictor"]
        body = {"status": "ok" if p is not None else "error", "model": getattr(p, "name", None),
                "version": __version__, "labels": list(LABELS), "max_rows": state["max_rows"],
                "load_seconds": state["load_seconds"], "error": state["error"],
                "has_figure": any(f.is_file() for f in FIGURE_CANDIDATES)}
        return JSONResponse(body, status_code=200 if p is not None else 503)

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

    @app.post("/api/predict-file")
    def predict_file(file: UploadFile = File(..., description="input.csv or .xlsx with the columns Id and text"),
                     group_id: int = Form(11)):
        p = ready()
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        work = Path(tempfile.mkdtemp(prefix="terralens_"))
        try:
            with lock:
                out, summary = predict_upload(p, data, file.filename, group_id=group_id, work_dir=work,
                                              max_rows=state["max_rows"])
            content = out.read_bytes()
        except RequestError as e:
            raise HTTPException(400, detail=str(e)) from e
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
