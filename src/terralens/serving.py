"""Functions behind the hosted web app (deploy/space): classify one comment, explain it, predict a whole file.

Everything goes through the same code as the command line (``terralens.predict.predict_texts`` and ``run_file``),
so the web app and ``python -m terralens.predict`` write identical ``output_<group_id>.csv`` files with the same
Id checks.

Usage (from Python):
    from terralens.inference import load_predictor
    from terralens.serving import classify, predict_upload
    predictor = load_predictor(["outputs/models/cv_mmbert_r0_safetynet"], device="cpu")
    classify(predictor, "जलवायु परिवर्तन एक गंभीर खतरा है")
    predict_upload(predictor, open("input.csv", "rb").read(), "input.csv", group_id=11, work_dir="tmp")
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from terralens import CLAIM, LABELS, __version__

MAX_ROWS = 5000
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_TEXT_CHARS = 5000
MAX_OCCLUSION_WORDS = 60
ALLOWED_SUFFIXES = (".csv", ".xlsx")


class RequestError(ValueError):
    """A problem with the user's input (shown to the user as is)."""


def model_reference_list(value: str | None) -> list[str]:
    """``TERRALENS_MODEL`` value -> list of model references (comma-separated for an ensemble)."""
    refs = [r.strip() for r in (value or "").split(",") if r.strip()]
    if not refs:
        raise RequestError("TERRALENS_MODEL is not set: give a model folder or Hub repo id (comma-separated for an "
                           "ensemble)")
    return refs


def set_cpu_threads(n: int | None = None) -> int:
    """torch CPU threads: ``n``, else ``$TERRALENS_THREADS``, else every core (the free Space has 2 vCPU)."""
    import torch

    if n is None:
        env = os.environ.get("TERRALENS_THREADS", "").strip()
        n = int(env) if env.isdigit() and int(env) > 0 else (os.cpu_count() or 1)
    n = max(1, int(n))
    torch.set_num_threads(n)
    return n


def serving_device() -> str:
    """'cuda' when a GPU is visible (QLoRA then loads in 4-bit), else 'cpu'; ``$TERRALENS_DEVICE`` overrides."""
    forced = os.environ.get("TERRALENS_DEVICE", "").strip().lower()
    if forced in ("cpu", "cuda"):
        return forced
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _cards(predictor) -> list[dict]:
    if hasattr(predictor, "members"):
        return [c for m in predictor.members for c in _cards(m)]
    card = getattr(predictor, "card", None)
    return [card] if card else []


def model_info(predictor) -> dict:
    """Name, type, base model and the metrics recorded in the model card(s) (nothing is computed here)."""
    cards = _cards(predictor)
    members = []
    for c in cards:
        td = c.get("training_data") or {}
        members.append({
            "exp_id": c.get("exp_id"), "model_type": c.get("model_type"), "base_model": c.get("base_model"),
            "role": c.get("role"), "seed": c.get("seed"), "max_length": c.get("max_length"),
            "val_metrics": c.get("val_metrics"), "reported_metrics": c.get("reported_metrics"),
            "training_rows": td.get("rows"), "training_rows_by_source": td.get("rows_by_source"),
            "training_rows_by_label": td.get("rows_by_label"), "training_note": c.get("training_note"),
            "created": c.get("created"),
        })
    weights = getattr(predictor, "weights", None)
    return {"name": getattr(predictor, "name", "model"), "version": __version__, "labels": list(LABELS),
            "claim": CLAIM, "ensemble": hasattr(predictor, "members"),
            "weights": [round(float(w), 4) for w in weights] if weights is not None else None,
            "members": members}


def _check_text(text) -> str:
    if not isinstance(text, str):
        raise RequestError("text must be a string")
    if len(text) > MAX_TEXT_CHARS:
        raise RequestError(f"text is {len(text)} characters long; the limit is {MAX_TEXT_CHARS}")
    return text


def words_of(text: str) -> list[str]:
    """Whitespace-separated tokens, in order (punctuation stays attached, as the reader sees it)."""
    return text.split()


def word_importance(predictor, text: str, label: str, max_words: int = MAX_OCCLUSION_WORDS) -> list[dict]:
    """Leave-one-word-out occlusion: drop in P(label) when each word is removed (positive = supports the label).

    Only the first ``max_words`` words are scored; later words get ``weight`` None. All variants are scored in one
    batch. Words whose removal leaves no text get weight 0.
    """
    from terralens.preprocess import model_text

    words = words_of(text)
    if not words:
        return []
    k = LABELS.index(label)
    n = min(len(words), max_words)
    variants, slots = [text], []
    for i in range(n):
        v = " ".join(words[:i] + words[i + 1:])
        if model_text(v).strip():
            slots.append(i)
            variants.append(v)
    proba = predictor.predict_proba(variants)
    base = float(proba[0][k])
    weights = [0.0] * n + [None] * (len(words) - n)
    for j, i in enumerate(slots, start=1):
        weights[i] = round(base - float(proba[j][k]), 4)
    return [{"word": w, "weight": wt} for w, wt in zip(words, weights)]


def classify(predictor, text, explain: bool = True) -> dict:
    """Label, the three probabilities (in LABELS order) and, optionally, word importances for one comment.

    Text that is empty after cleaning (only links, mentions or spaces) gets ``None`` without running the model, as
    in ``terralens.predict``; then ``probabilities`` is None.
    """
    from terralens.predict import EMPTY_LABEL
    from terralens.preprocess import model_text

    text = _check_text(text)
    if not model_text(text).strip():
        return {"label": EMPTY_LABEL, "probabilities": None, "words": [], "empty": True,
                "note": "The comment is empty after cleaning (only links, mentions or spaces), so it gets None."}
    proba = predictor.predict_proba([text])[0]
    label = LABELS[int(proba.argmax())]
    out = {"label": label, "probabilities": {lab: round(float(p), 6) for lab, p in zip(LABELS, proba)},
           "words": [], "empty": False}
    if explain:
        out["words"] = word_importance(predictor, text, label)
    return out


def _upload_name(filename: str | None) -> str:
    name = Path(filename or "input.csv").name
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise RequestError(f"'{name}' is not a .csv or .xlsx file; upload input.csv with the columns Id and text")
    return "input" + suffix


def check_upload(data: bytes, filename: str | None, group_id: int = 11, work_dir: str | Path | None = None,
                 max_rows: int = MAX_ROWS) -> tuple[Path, int]:
    """Write ``data`` to ``work_dir`` and check it (type, size, columns, rows). Returns (input path, row count).

    Raises RequestError for a bad upload, so a bad file is refused before any job is queued.
    """
    from terralens.predict import read_input

    if not isinstance(group_id, int) or isinstance(group_id, bool) or not 0 <= group_id <= 9999:
        raise RequestError("group id must be a whole number from 0 to 9999")
    if not data:
        raise RequestError("the uploaded file is empty; the input must have the columns Id and text")
    if len(data) > MAX_UPLOAD_BYTES:
        raise RequestError(f"the file is {len(data) / 1e6:.1f} MB; the limit is {MAX_UPLOAD_BYTES / 1e6:.0f} MB")
    work = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="terralens_"))
    work.mkdir(parents=True, exist_ok=True)
    src = work / _upload_name(filename)
    src.write_bytes(data)
    try:
        n = len(read_input(src))
    except (ValueError, FileNotFoundError) as e:
        raise RequestError(str(e).replace(str(src), "the uploaded file")) from e
    if n == 0:
        raise RequestError("the file has a header but no rows")
    if n > max_rows:
        raise RequestError(f"the file has {n} rows; this route accepts at most {max_rows}. Split the file or use "
                           f"the command line (python -m terralens.predict)")
    return src, n


def run_checked(predictor, src: Path, group_id: int = 11, progress=None) -> tuple[Path, dict]:
    """Run ``terralens.predict.run_file`` on a file from ``check_upload``; returns (output path, summary).

    The output file passes exactly the checks of the command line; on a failed check RequestError is raised and no
    file is left behind.
    """
    from terralens.predict import SubmissionError, run_file

    src = Path(src)
    work = src.parent
    try:
        rep = run_file(predictor, src, work, group_id, progress=progress)
    except (SubmissionError, ValueError) as e:
        raise RequestError(str(e).replace(str(src), "the uploaded file")) from e
    out = Path(rep["output"])
    warnings = []
    if rep["duplicate_ids"]:
        warnings.append(f"{len(rep['duplicate_ids'])} duplicate Ids; every row was kept")
    if rep["joined_rows"]:
        warnings.append(f"{rep['joined_rows']} rows had extra unquoted fields that were joined back into the text")
    if rep["empty_text_rows"]:
        warnings.append(f"{rep['empty_text_rows']} rows with empty text were labelled None")
    if rep["empty_after_cleaning_rows"]:
        warnings.append(f"{rep['empty_after_cleaning_rows']} rows with only links or mentions were labelled None")
    summary = {"file": out.name, "rows": rep["rows"], "seconds": rep["seconds"],
               "rows_per_second": rep["rows_per_second"], "label_counts": rep["label_counts"],
               "duplicate_id_count": len(rep["duplicate_ids"]), "warnings": warnings,
               "checks_passed": rep["checks_passed"], "model": getattr(predictor, "name", "model")}
    return out, summary


def predict_upload(predictor, data: bytes, filename: str | None, group_id: int = 11,
                   work_dir: str | Path | None = None, max_rows: int = MAX_ROWS) -> tuple[Path, dict]:
    """``check_upload`` then ``run_checked`` in one call (synchronous); returns (output path, summary)."""
    src, _ = check_upload(data, filename, group_id=group_id, work_dir=work_dir, max_rows=max_rows)
    return run_checked(predictor, src, group_id=group_id)


def run_job_file(predictor, src: Path, group_id: int = 11, progress=None, llm=None) -> tuple[Path, dict]:
    """``run_checked``; with an LLM client, the hybrid rule (local model first, then the LLM vote, fixed weights).

    The output file stays Id,label only. The summary gets an ``llm`` block: provider(s), rows sent, rows labelled by
    the LLM, rows that kept the local label, requests, labels changed by the vote and why the LLM stopped early.
    """
    if llm is None:
        out, summary = run_checked(predictor, src, group_id=group_id, progress=progress)
        summary["llm"] = None
        return out, summary
    from terralens.llm_api import HybridPredictor

    hybrid = HybridPredictor(predictor, llm)
    out, summary = run_checked(hybrid, src, group_id=group_id, progress=progress)
    rep = hybrid.last_report or {}
    summary["llm"] = {k: rep.get(k) for k in ("providers", "local_weight", "rows", "rows_labelled", "rows_local_only",
                                              "labels_changed_by_llm", "requests", "by_provider", "stopped",
                                              "seconds")}
    summary["llm"]["errors"] = len(rep.get("errors") or [])
    if rep.get("rows_local_only"):
        summary["warnings"].append(f"{rep['rows_local_only']} rows kept the local model's label (LLM vote not "
                                   f"available for them)")
    return out, summary


# ------------------------------------------------------------------------------------------------ background jobs


class JobQueue:
    """File predictions as background jobs, run one at a time by a single worker thread (FIFO).

    ``submit`` checks the upload at once (a bad file raises RequestError and is never queued) and returns the job
    id. ``status`` gives state (queued / running / done / error), rows done and total, the queue position and an
    ETA from the rows-per-second so far. ``output`` returns the finished file's path. Finished jobs are kept for
    ``keep_seconds`` (default 6 h), then their folders are deleted. ``get_predictor`` is called when a job starts,
    so jobs submitted while the model loads wait for it.
    """

    def __init__(self, get_predictor, max_rows: int = MAX_ROWS, keep_seconds: float = 6 * 3600,
                 root: str | Path | None = None, llm=None):
        import threading
        from collections import deque

        self.get_predictor, self.max_rows, self.keep_seconds = get_predictor, max_rows, keep_seconds
        # Optional LLM vote (terralens.llm_api.LLMClient): file jobs then use the hybrid rule, see run_job_file.
        self.llm = llm
        self.root = Path(root) if root is not None else Path(tempfile.mkdtemp(prefix="terralens_jobs_"))
        self.root.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, dict] = {}
        self.order: deque[str] = deque()
        self.cond = threading.Condition()
        self.worker = threading.Thread(target=self._loop, name="terralens-jobs", daemon=True)
        self.worker.start()

    def submit(self, data: bytes, filename: str | None, group_id: int = 11) -> dict:
        import time
        import uuid

        self._cleanup()
        job_id = uuid.uuid4().hex
        work = self.root / job_id
        try:
            src, n = check_upload(data, filename, group_id=group_id, work_dir=work, max_rows=self.max_rows)
        except Exception:
            import shutil

            shutil.rmtree(work, ignore_errors=True)
            raise
        job = {"job_id": job_id, "status": "queued", "group_id": group_id, "rows_total": n, "rows_done": 0,
               "submitted": time.time(), "started": None, "finished": None, "error": None, "summary": None,
               "src": src, "output": None}
        with self.cond:
            self.jobs[job_id] = job
            self.order.append(job_id)
            self.cond.notify_all()
        return self.status(job_id)

    def status(self, job_id: str) -> dict | None:
        import time

        with self.cond:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            out = {k: job[k] for k in ("job_id", "status", "group_id", "rows_total", "rows_done", "error",
                                       "summary")}
            now = time.time()
            # jobs that run before this one (the running job included); 0 once it runs or has finished
            out["jobs_ahead"] = list(self.order).index(job_id) if job["status"] == "queued" else 0
            out["elapsed_seconds"] = round((job["finished"] or now) - job["started"], 1) if job["started"] else 0.0
            out["eta_seconds"] = None
            if job["status"] == "running" and job["rows_done"] > 0 and out["elapsed_seconds"] > 0:
                rate = job["rows_done"] / out["elapsed_seconds"]
                out["eta_seconds"] = round((job["rows_total"] - job["rows_done"]) / rate, 1)
            elif job["status"] == "done":
                out["eta_seconds"] = 0.0
            out["file"] = job["output"].name if job["output"] is not None else None
            return out

    def output(self, job_id: str) -> Path | None:
        with self.cond:
            job = self.jobs.get(job_id)
            return job["output"] if job and job["status"] == "done" else None

    def wait(self, job_id: str, timeout: float | None = None) -> dict | None:
        """Block until the job is done or failed (tests and scripts)."""
        with self.cond:
            self.cond.wait_for(lambda: self.jobs.get(job_id, {}).get("status") in ("done", "error", None),
                               timeout=timeout)
        return self.status(job_id)

    def _progress(self, job: dict):
        def hook(done: int, total: int) -> None:
            with self.cond:
                job["rows_done"] = int(done)
        return hook

    def _loop(self) -> None:
        import time

        while True:
            with self.cond:
                self.cond.wait_for(lambda: bool(self.order))
                job = self.jobs[self.order[0]]
                job["status"], job["started"] = "running", time.time()
            try:
                out, summary = run_job_file(self.get_predictor(), job["src"], job["group_id"],
                                            progress=self._progress(job), llm=self.llm)
                result = {"status": "done", "output": out, "summary": summary, "rows_done": job["rows_total"]}
            except RequestError as e:
                result = {"status": "error", "error": str(e)}
            except Exception as e:  # keep the worker alive; report the problem on the job
                result = {"status": "error", "error": f"prediction failed: {type(e).__name__}: {e}"}
            with self.cond:
                job.update(result)
                job["finished"] = time.time()
                self.order.popleft()
                self.cond.notify_all()

    def _cleanup(self) -> None:
        import shutil
        import time

        now = time.time()
        with self.cond:
            old = [j for j, job in self.jobs.items()
                   if job["finished"] is not None and now - job["finished"] > self.keep_seconds]
            for j in old:
                del self.jobs[j]
        for j in old:
            shutil.rmtree(self.root / j, ignore_errors=True)
