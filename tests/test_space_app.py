"""Web app (deploy/space): terralens.serving functions, the FastAPI endpoints and the Space build, on the tiny model."""

from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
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
    assert {"/api/health", "/api/classify", "/api/predict-file"} <= set(paths)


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


def test_api_predict_file_keeps_id_order_and_duplicates(client, tmp_path):
    data = write_input(tmp_path / "input.csv")
    r = client.post("/api/predict-file", files={"file": ("input.csv", data, "text/csv")}, data={"group_id": "7"})
    assert r.status_code == 200, r.text
    assert 'filename="output_7.csv"' in r.headers["content-disposition"]
    rows = read_output(r.content)
    assert rows[0] == ["Id", "label"] and [x[0] for x in rows[1:]] == AWKWARD_IDS
    assert all(x[1] in LABELS for x in rows[1:])
    assert rows[4][1] == "None" and rows[5][1] == "None"  # empty text and links-only rows
    summary = json.loads(r.headers["X-TerraLens-Summary"])
    assert summary["rows"] == 8 and summary["duplicate_id_count"] == 1 and summary["file"] == "output_7.csv"


def test_api_predict_file_default_group_and_same_as_cli(client, tiny_predictor, tmp_path):
    from terralens.predict import run_file

    data = write_input(tmp_path / "input.csv")
    r = client.post("/api/predict-file", files={"file": ("input.csv", data, "text/csv")})
    assert r.status_code == 200 and 'filename="output_11.csv"' in r.headers["content-disposition"]
    cli = Path(run_file(tiny_predictor, tmp_path / "input.csv", tmp_path / "cli", 11)["output"])
    assert r.content == cli.read_bytes()


def test_api_predict_file_errors(client, tmp_path):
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


def test_model_load_failure_is_reported(main_mod, monkeypatch):
    monkeypatch.delenv("TERRALENS_MODEL", raising=False)
    with TestClient(main_mod.create_app()) as c:
        h = c.get("/api/health")
        assert h.status_code == 503 and h.json()["status"] == "error" and "TERRALENS_MODEL" in h.json()["error"]
        assert c.post("/api/classify", json={"text": "garmi"}).status_code == 503
        assert c.get("/").status_code == 200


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
