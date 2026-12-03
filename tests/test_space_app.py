"""Web app (deploy/space): terralens.serving functions, the FastAPI endpoints and the Space build, on the tiny model."""

from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from terralens import LABELS
from terralens.serving import RequestError, classify, model_reference_list, predict_upload, word_importance

ROOT = Path(__file__).resolve().parents[1]

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402


def load_main():
    spec = importlib.util.spec_from_file_location("terralens_space_main", ROOT / "deploy" / "space" / "app" / "main.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def main_mod():
    return load_main()


@pytest.fixture(scope="module")
def client(main_mod, tiny_predictor):
    with TestClient(main_mod.create_app(tiny_predictor, max_rows=50)) as c:
        yield c


AWKWARD_IDS = ["007", "a b", "x,1", "দশ", "007", "-1", "1e3", "id\"q"]
TEXTS = ["जलवायु परिवर्तन गंभीर है", "climate change is a hoax yaar", "ভিডিওটা ভালো", "",
         "https://example.com @user", "garmi badh rahi hai", "global warming sach hai", "nice video"]


def write_input(path: Path, ids=AWKWARD_IDS, texts=TEXTS, header=("Id", "text")) -> bytes:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(zip(ids, texts))
    return path.read_bytes()


def read_output(content: bytes) -> list[list[str]]:
    return list(csv.reader(content.decode("utf-8").splitlines()))


# ------------------------------------------------------------------------------------------------ serving functions


def test_model_reference_list():
    assert model_reference_list(" a/b , ./m ") == ["a/b", "./m"]
    with pytest.raises(RequestError):
        model_reference_list("")


def test_classify_probabilities_and_one_weight_per_word(tiny_predictor):
    text = "climate change sach hai bhai"
    out = classify(tiny_predictor, text)
    assert out["label"] in LABELS
    assert abs(sum(out["probabilities"].values()) - 1) < 1e-4
    assert [w["word"] for w in out["words"]] == text.split()
    assert all(isinstance(w["weight"], float) for w in out["words"])


def test_classify_empty_after_cleaning_and_limits(tiny_predictor):
    out = classify(tiny_predictor, "https://example.com @someone")
    assert out["label"] == "None" and out["probabilities"] is None and out["empty"]
    with pytest.raises(RequestError):
        classify(tiny_predictor, "x" * 5001)
    with pytest.raises(RequestError):
        classify(tiny_predictor, 3)
    assert classify(tiny_predictor, "garmi badh rahi hai", explain=False)["words"] == []


def test_word_importance_caps_scored_words(tiny_predictor):
    words = word_importance(tiny_predictor, " ".join(f"w{i}" for i in range(8)), "Favour", max_words=5)
    assert len(words) == 8
    assert all(w["weight"] is not None for w in words[:5]) and all(w["weight"] is None for w in words[5:])


def test_predict_upload_keeps_ids_and_rejects_bad_input(tiny_predictor, tmp_path):
    data = write_input(tmp_path / "in.csv")
    out, summary = predict_upload(tiny_predictor, data, "my input.CSV", group_id=11, work_dir=tmp_path / "w")
    rows = read_output(out.read_bytes())
    assert rows[0] == ["Id", "label"] and [r[0] for r in rows[1:]] == AWKWARD_IDS
    assert out.name == "output_11.csv" and summary["rows"] == len(AWKWARD_IDS) and summary["checks_passed"]
    assert summary["duplicate_id_count"] == 1 and any("duplicate" in w for w in summary["warnings"])
    with pytest.raises(RequestError, match="at most 3"):
        predict_upload(tiny_predictor, data, "in.csv", work_dir=tmp_path / "w2", max_rows=3)
    with pytest.raises(RequestError, match=r"\.csv or \.xlsx"):
        predict_upload(tiny_predictor, data, "in.txt", work_dir=tmp_path / "w3")
    with pytest.raises(RequestError):
        predict_upload(tiny_predictor, b"", "in.csv", work_dir=tmp_path / "w4")
    with pytest.raises(RequestError):
        predict_upload(tiny_predictor, data, "in.csv", group_id=-1, work_dir=tmp_path / "w5")


# ------------------------------------------------------------------------------------------------ API


def test_health_model_and_pages(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["labels"] == LABELS and h["model"] and h["version"]
    assert isinstance(h["has_figure"], bool)
    m = client.get("/api/model").json()
    assert m["labels"] == LABELS and m["members"][0]["model_type"] == "encoder"
    page = client.get("/")
    assert page.status_code == 200 and "Classify a comment" in page.text and "Predict a file" in page.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/api/health", "/api/classify", "/api/predict-file", "/api/jobs/{job_id}",
            "/api/jobs/{job_id}/download", "/api/predict-file-sync"} <= set(paths)
    assert h["ready"] is True


def test_page_has_no_external_requests():
    static = ROOT / "deploy" / "space" / "app" / "static"
    for f in static.glob("*.*"):
        if f.suffix in (".html", ".css", ".js"):
            txt = f.read_text(encoding="utf-8")
            assert "cdn" not in txt.lower() and "googleapis" not in txt, f.name
            assert "prefers-color-scheme" not in txt, f.name  # light mode only


def test_api_classify(client):
    r = client.post("/api/classify", json={"text": "ye global warming sab bakwas hai"})
    assert r.status_code == 200
    out = r.json()
    assert out["label"] in LABELS and set(out["probabilities"]) == set(LABELS)
    assert len(out["words"]) == 6
    assert client.post("/api/classify", json={"text": "x" * 6000}).status_code == 400
    assert client.post("/api/classify", json={}).status_code == 422


def run_job(client, data: bytes, group_id: str | None = None, timeout: float = 60.0):
    """POST /api/predict-file, poll the job like the page does, return (final status, download response)."""
    form = {"group_id": group_id} if group_id is not None else None
    r = client.post("/api/predict-file", files={"file": ("input.csv", data, "text/csv")}, data=form)
    assert r.status_code == 202, r.text
    job = r.json()
    assert job["status"] in ("queued", "running", "done") and job["rows_total"] > 0
    assert r.headers["location"] == f"/api/jobs/{job['job_id']}"
    t0 = time.time()
    while job["status"] not in ("done", "error"):
        assert time.time() - t0 < timeout, job
        time.sleep(0.05)
        job = client.get(f"/api/jobs/{job['job_id']}").json()
    return job, client.get(f"/api/jobs/{job['job_id']}/download")


def test_api_predict_file_job_keeps_id_order_and_duplicates(client, tmp_path):
    data = write_input(tmp_path / "input.csv")
    job, r = run_job(client, data, group_id="7")
    assert job["status"] == "done" and job["rows_done"] == job["rows_total"] == 8 and job["eta_seconds"] == 0
    assert r.status_code == 200, r.text
    assert 'filename="output_7.csv"' in r.headers["content-disposition"]
    rows = read_output(r.content)
    assert rows[0] == ["Id", "label"] and [x[0] for x in rows[1:]] == AWKWARD_IDS
    assert all(x[1] in LABELS for x in rows[1:])
    assert rows[4][1] == "None" and rows[5][1] == "None"  # empty text and links-only rows
    summary = json.loads(r.headers["X-TerraLens-Summary"])
    assert summary == job["summary"]
    assert summary["rows"] == 8 and summary["duplicate_id_count"] == 1 and summary["file"] == "output_7.csv"


def test_api_predict_file_job_default_group_and_same_as_cli(client, tiny_predictor, tmp_path):
    from terralens.predict import run_file

    data = write_input(tmp_path / "input.csv")
    job, r = run_job(client, data)
    assert r.status_code == 200 and 'filename="output_11.csv"' in r.headers["content-disposition"]
    cli = Path(run_file(tiny_predictor, tmp_path / "input.csv", tmp_path / "cli", 11)["output"])
    assert r.content == cli.read_bytes()
    sync = client.post("/api/predict-file-sync", files={"file": ("input.csv", data, "text/csv")})
    assert sync.status_code == 200 and sync.content == cli.read_bytes()


def test_api_predict_file_errors_are_refused_before_queueing(client, tmp_path):
    bad = write_input(tmp_path / "bad.csv", header=("Id", "comment"))
    r = client.post("/api/predict-file", files={"file": ("bad.csv", bad, "text/csv")})
    assert r.status_code == 400 and "text" in r.json()["detail"]
    many = write_input(tmp_path / "many.csv", ids=[str(i) for i in range(51)], texts=["garmi"] * 51)
    r = client.post("/api/predict-file", files={"file": ("many.csv", many, "text/csv")})
    assert r.status_code == 400 and "at most 50" in r.json()["detail"]
    r = client.post("/api/predict-file", files={"file": ("x.pdf", b"%PDF", "application/pdf")})
    assert r.status_code == 400
    good = write_input(tmp_path / "good.csv")
    r = client.post("/api/predict-file", files={"file": ("good.csv", good, "text/csv")}, data={"group_id": "abc"})
    assert r.status_code == 422
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.get("/api/jobs/nope/download").status_code == 404


def test_api_predict_file_sync_only_for_small_files(main_mod, tiny_predictor, tmp_path):
    with TestClient(main_mod.create_app(tiny_predictor, max_rows=100, sync_max_rows=5)) as c:
        data = write_input(tmp_path / "input.csv")  # 8 rows
        r = c.post("/api/predict-file-sync", files={"file": ("input.csv", data, "text/csv")})
        assert r.status_code == 400 and "at most 5" in r.json()["detail"] and "/api/predict-file" in r.json()["detail"]
        job, d = run_job(c, data)  # the job route takes it
        assert job["status"] == "done" and d.status_code == 200


def test_model_load_failure_is_reported(main_mod, monkeypatch):
    monkeypatch.delenv("TERRALENS_MODEL", raising=False)
    with TestClient(main_mod.create_app()) as c:
        assert c.app.state.loaded.wait(30)
        h = c.get("/api/health")
        body = h.json()
        assert h.status_code == 503 and body["status"] == "error" and not body["ready"]
        assert "TERRALENS_MODEL" in body["error"]
        assert c.post("/api/classify", json={"text": "garmi"}).status_code == 503
        assert c.get("/").status_code == 200


def test_model_loads_in_background_and_health_reports_ready(main_mod, monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(main_mod, "load_from_env", lambda device: (gate.wait(10), FakePredictor())[1])
    with TestClient(main_mod.create_app()) as c:
        h = c.get("/api/health")  # the server answers while the model loads
        assert h.status_code == 503 and h.json()["status"] == "loading" and not h.json()["ready"]
        assert c.post("/api/classify", json={"text": "garmi"}).status_code == 503
        gate.set()
        assert c.app.state.loaded.wait(10)
        h = c.get("/api/health").json()
        assert h["status"] == "ok" and h["ready"] and h["model"] == "fake" and h["device"] in ("cpu", "cuda")


# ------------------------------------------------------------------------------------------------ job queue


class FakePredictor:
    """Deterministic stand-in: label from the text length; records how many calls run at the same time."""

    name = "fake"

    def __init__(self, delay: float = 0.0, fail_on: str | None = None):
        self.delay, self.fail_on = delay, fail_on
        self.active = self.max_active = 0
        self.lock = threading.Lock()

    def predict_proba(self, texts, progress=None):
        import numpy as np

        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.fail_on and any(self.fail_on in t for t in texts):
                raise RuntimeError("boom")
            out = np.zeros((len(texts), len(LABELS)))
            for i, t in enumerate(texts):
                out[i, len(t) % len(LABELS)] = 1.0
                if progress is not None and (i + 1) % 2 == 0:
                    time.sleep(self.delay)
                    progress(i + 1, len(texts))
            if progress is not None:
                progress(len(texts), len(texts))
            return out
        finally:
            with self.lock:
                self.active -= 1


def test_job_queue_runs_one_job_at_a_time_and_keeps_ids(tmp_path):
    from terralens.serving import JobQueue

    fake = FakePredictor(delay=0.02)
    q = JobQueue(lambda: fake, root=tmp_path / "jobs")
    ids = [f"{i:03d}" for i in range(20)] + ["x,1", "007"]
    data = write_input(tmp_path / "in.csv", ids=ids, texts=[f"garmi {'a' * i}" for i in range(len(ids))])
    jobs = [q.submit(data, "in.csv", group_id=g) for g in (1, 2, 3)]
    assert all(j["status"] in ("queued", "running") for j in jobs)
    assert q.status(jobs[2]["job_id"])["jobs_ahead"] >= 1
    done = [q.wait(j["job_id"], timeout=30) for j in jobs]
    assert [d["status"] for d in done] == ["done"] * 3
    assert fake.max_active == 1  # never two predictions at once
    starts = [q.jobs[j["job_id"]]["started"] for j in jobs]
    ends = [q.jobs[j["job_id"]]["finished"] for j in jobs]
    assert starts == sorted(starts) and all(ends[i] <= starts[i + 1] for i in range(2))  # FIFO, one at a time
    for d, g in zip(done, (1, 2, 3)):
        out = q.output(d["job_id"])
        assert out.name == f"output_{g}.csv" and d["rows_done"] == d["rows_total"] == len(ids)
        rows = read_output(out.read_bytes())
        assert [r[0] for r in rows[1:]] == ids


def test_job_queue_reports_progress_and_eta(tmp_path):
    from terralens.serving import JobQueue

    fake = FakePredictor(delay=0.05)
    q = JobQueue(lambda: fake, root=tmp_path / "jobs")
    data = write_input(tmp_path / "in.csv", ids=[str(i) for i in range(40)], texts=["garmi hai"] * 40)
    job = q.submit(data, "in.csv")
    seen = []
    t0 = time.time()
    while time.time() - t0 < 30:
        s = q.status(job["job_id"])
        if s["status"] == "running" and 0 < s["rows_done"] < s["rows_total"]:
            seen.append(s)
        if s["status"] == "done":
            break
        time.sleep(0.01)
    assert seen and seen[-1]["eta_seconds"] is not None and seen[-1]["eta_seconds"] > 0
    assert [s["rows_done"] for s in seen] == sorted(s["rows_done"] for s in seen)
    assert q.status(job["job_id"])["status"] == "done"


def test_job_queue_reports_errors_and_keeps_working(tmp_path):
    from terralens.serving import JobQueue

    fake = FakePredictor(fail_on="BOOM")
    q = JobQueue(lambda: fake, root=tmp_path / "jobs")
    bad = q.submit(write_input(tmp_path / "a.csv", ids=["1", "2"], texts=["ok", "BOOM"]), "a.csv")
    good = q.submit(write_input(tmp_path / "b.csv", ids=["1", "2"], texts=["ok", "fine"]), "b.csv")
    b = q.wait(bad["job_id"], timeout=30)
    assert b["status"] == "error" and "boom" in b["error"] and q.output(bad["job_id"]) is None
    assert not list((tmp_path / "jobs" / bad["job_id"]).glob("output_*.csv"))  # no partial file left
    assert q.wait(good["job_id"], timeout=30)["status"] == "done"
    with pytest.raises(RequestError):
        q.submit(b"", "c.csv")
    with pytest.raises(RequestError, match="at most"):
        JobQueue(lambda: fake, max_rows=1, root=tmp_path / "j2").submit(
            write_input(tmp_path / "c.csv", ids=["1", "2"], texts=["a", "b"]), "c.csv")


def test_job_queue_waits_for_the_model_and_reports_load_failure(tmp_path):
    from terralens.serving import JobQueue

    def broken():
        raise RuntimeError("the model is not loaded: TERRALENS_MODEL is not set")

    q = JobQueue(broken, root=tmp_path / "jobs")
    j = q.submit(write_input(tmp_path / "a.csv", ids=["1"], texts=["ok"]), "a.csv")
    s = q.wait(j["job_id"], timeout=30)
    assert s["status"] == "error" and "TERRALENS_MODEL" in s["error"]


def test_progress_does_not_change_predictions(tiny_predictor):
    from terralens.predict import predict_texts

    texts = TEXTS * 9  # more than one batch
    calls = []
    with_progress, _ = predict_texts(tiny_predictor, texts, progress=lambda d, t: calls.append((d, t)))
    assert with_progress == predict_texts(tiny_predictor, texts)[0]
    assert calls[-1] == (len(texts), len(texts)) and all(t == len(texts) for _, t in calls)
    assert [d for d, _ in calls] == sorted(d for d, _ in calls)


def test_set_cpu_threads_and_device(monkeypatch):
    import torch

    from terralens.serving import serving_device, set_cpu_threads

    before = torch.get_num_threads()
    try:
        assert set_cpu_threads(2) == 2 and torch.get_num_threads() == 2
        monkeypatch.setenv("TERRALENS_THREADS", "1")
        assert set_cpu_threads() == 1
    finally:
        torch.set_num_threads(before)
    monkeypatch.setenv("TERRALENS_DEVICE", "cpu")
    assert serving_device() == "cpu"
    monkeypatch.delenv("TERRALENS_DEVICE")
    assert serving_device() == ("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------------------------------------ Space build


def test_build_space_is_self_contained(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_space

    out = tmp_path / "space"
    files = build_space.build(out, model_id="user/model")
    names = {p.relative_to(out).as_posix() for p in files}
    assert {"Dockerfile", "README.md", "requirements.txt", "app/main.py", "app/static/index.html",
            "terralens/serving.py", "terralens/predict.py"} <= names
    assert "sdk: docker" in (out / "README.md").read_text(encoding="utf-8")
    vote = json.loads((out / "app" / "static" / "llm_vote.json").read_text(encoding="utf-8"))
    hybrid = json.loads((ROOT / "results" / "hybrid_test_check.json").read_text(encoding="utf-8"))
    assert vote["macro_f1"] == round(hybrid["variants"]["gemini"]["hybrid"]["macro_f1"], 4)
    assert vote["against_f1"] == round(hybrid["variants"]["gemini"]["hybrid"]["against_f1"], 4)
    assert "optimistic" in vote["note"]
    code = ("import sys; sys.path[:0] = [sys.argv[1]]; import app.main as m, terralens; "
            "from pathlib import Path; assert Path(terralens.__file__).resolve().parent == Path(sys.argv[1]).resolve() / 'terralens'; "
            "import terralens.inference, terralens.predict, terralens.language, terralens.model_inputs; print('ok')")
    r = subprocess.run([sys.executable, "-I", "-c", code, str(out)], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-2000:]
    with pytest.raises(SystemExit):  # never replaces a folder that is not a Space build
        (tmp_path / "other").mkdir()
        (tmp_path / "other" / "keep.txt").write_text("x")
        build_space.build(tmp_path / "other")
    assert build_space.space_url("User_A/terra.lens") == "https://user-a-terra-lens.hf.space"


def test_page_group_id_is_fixed_to_11():
    static = ROOT / "deploy" / "space" / "app" / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    js = (static / "app.js").read_text(encoding="utf-8")
    assert 'id="group-id"' not in html and "output_11.csv" in html
    assert "const GROUP_ID = 11;" in js and 'form.append("group_id", String(GROUP_ID))' in js
