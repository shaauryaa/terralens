"""LLM vote client and hybrid rule (no network: a fake HTTP post)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from terralens import LABELS  # noqa: E402
from terralens import llm_api  # noqa: E402
from terralens.llm_api import (PROVIDERS, HybridPredictor, LLMClient, client_from_env, combine,  # noqa: E402
                               parse_labels, prompt_path)


def gemini_answer(labels):
    text = json.dumps({"labels": [{"id": str(i), "label": lab, "confidence": "high", "tags": []}
                                  for i, lab in enumerate(labels, start=1)]})
    return 200, {}, json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}}]})


class FakePost:
    """Answers each request from a script of (status, headers, body) or a callable(n_items)."""

    def __init__(self, script):
        self.script, self.calls = list(script), []

    def __call__(self, url, headers, body, timeout):
        if "generativelanguage" in url:
            items = json.loads(body["contents"][0]["parts"][0]["text"])
        else:
            items = json.loads(body["messages"][1]["content"])
        self.calls.append((url, len(items)))
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        return step(len(items)) if callable(step) else step


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def client(script, providers=("gemini",), **kw):
    clock = Clock()
    post = FakePost(script)
    c = LLMClient([(PROVIDERS[p], "k") for p in providers], post=post, sleep=clock.sleep, clock=clock,
                  system="system prompt", **kw)
    return c, post, clock


def all_favour(n):
    return gemini_answer(["Favour"] * n)


def test_parse_labels_keeps_valid_entries_only():
    text = json.dumps({"labels": [{"id": "1", "label": "favor"}, {"id": "2", "label": "maybe"},
                                  {"id": "3", "label": "Against"}, {"id": "3", "label": "None"},
                                  {"id": "9", "label": "None"}, {"id": "4", "label": "NONE"}]})
    assert parse_labels(text, 4) == {0: "Favour", 3: "None"}


def test_parse_labels_bad_json_is_transient():
    with pytest.raises(llm_api.Transient):
        parse_labels("not json", 3)


def test_label_batches_and_keeps_order():
    def answer(n):  # alternate labels so order mistakes show
        return gemini_answer([LABELS[i % 3] for i in range(n)])

    c, post, _ = client([answer], batch_size=20)
    labels, rep = c.label([f"t{i}" for i in range(45)])
    assert [n for _, n in post.calls] == [20, 20, 5]
    assert labels[:3] == ["Favour", "Against", "None"] and labels[20] == "Favour" and labels[44] == LABELS[4 % 3]
    assert rep["requests"] == 3 and rep["rows_labelled"] == 45 and rep["stopped"] is None


def test_rate_limit_is_respected_between_requests():
    c, post, clock = client([all_favour], batch_size=10)
    c.label(["x"] * 30)
    assert clock.t >= 2 * PROVIDERS["gemini"].min_interval


def test_request_budget_leaves_rest_unlabelled():
    c, _, _ = client([all_favour], batch_size=10, max_requests=2)
    labels, rep = c.label(["x"] * 35)
    assert labels.count("Favour") == 20 and labels[20:] == [None] * 15
    assert rep["stopped"] == "request budget" and rep["requests"] == 2


def test_time_budget_stops_early():
    c, _, _ = client([all_favour], batch_size=10, max_seconds=5.0)
    labels, rep = c.label(["x"] * 50)
    assert rep["stopped"] == "time budget" and 0 < rep["rows_labelled"] < 50


def test_retry_on_5xx_then_success():
    c, post, _ = client([(503, {}, "busy"), all_favour], batch_size=10)
    labels, rep = c.label(["x"] * 5)
    assert labels == ["Favour"] * 5 and rep["requests"] == 2 and len(rep["errors"]) == 1


def test_daily_limit_switches_to_groq():
    def groq_none(n):
        content = json.dumps({"labels": [{"id": str(i), "label": "None"} for i in range(1, n + 1)]})
        return 200, {}, json.dumps({"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})

    daily = (429, {}, json.dumps({"error": {"details": [{"violations": [{"quotaId": "RequestsPerDayPerModel"}]}]}}))
    c, post, _ = client([daily, groq_none], providers=("gemini", "groq"), batch_size=10)
    labels, rep = c.label(["x"] * 15)
    assert labels == ["None"] * 15
    assert rep["by_provider"] == {"groq": 15}
    assert "groq.com" in post.calls[-1][0]


def test_bad_key_drops_provider_and_leaves_rows_unlabelled():
    c, post, _ = client([(403, {}, "forbidden")], batch_size=10)
    labels, rep = c.label(["x"] * 25)
    assert labels == [None] * 25 and len(post.calls) == 1 and rep["stopped"] == "no provider left"


def test_combine_rule():
    local = np.array([[0.5, 0.1, 0.4], [0.2, 0.1, 0.7], [0.6, 0.3, 0.1]])
    out = combine(local, [None, "Against", "Favour"])
    assert np.allclose(out[0], local[0])
    assert np.allclose(out[1], 0.7 * local[1] + 0.3 * np.array([0, 1, 0]))
    assert np.allclose(out.sum(1), 1.0)


class FakeLocal:
    name = "fake"

    def predict_proba(self, texts, progress=None):
        p = np.tile([0.44, 0.10, 0.46], (len(texts), 1))
        if progress:
            progress(len(texts), len(texts))
        return p


def test_hybrid_predictor_reports_and_falls_back():
    c, _, _ = client([gemini_answer(["Favour"] * 3), (403, {}, "no")], batch_size=3)
    h = HybridPredictor(FakeLocal(), c)
    seen = []
    p = h.predict_proba(["a", "b", "c", "d", "e"], progress=lambda d, t: seen.append((d, t)))
    assert [LABELS[i] for i in p.argmax(1)] == ["Favour"] * 3 + ["None"] * 2
    assert h.last_report["rows_labelled"] == 3 and h.last_report["rows_local_only"] == 2
    assert h.last_report["labels_changed_by_llm"] == 3
    assert seen[-1][1] == 10 and seen[0] == (5, 10)


def test_client_from_env(monkeypatch):
    for k in ("GEMINI_API_KEY", "GROQ_API_KEY", "TERRALENS_LLM"):
        monkeypatch.delenv(k, raising=False)
    assert client_from_env() is None
    monkeypatch.setenv("GROQ_API_KEY", "g")
    c = client_from_env()
    assert c.describe() == ["groq:openai/gpt-oss-120b"]
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert [d.split(":")[0] for d in client_from_env().describe()] == ["gemini", "groq"]
    monkeypatch.setenv("TERRALENS_LLM", "off")
    assert client_from_env() is None


def test_prompt_is_the_labelling_prompt():
    assert prompt_path().read_text(encoding="utf-8") == (ROOT / "annotation" / "prompts" /
                                                         "compact_system.md").read_text(encoding="utf-8")


def test_job_runner_uses_hybrid_and_keeps_ids(tmp_path):
    from terralens.serving import JobQueue

    c, _, _ = client([gemini_answer(["Against"] * 4)], batch_size=4)
    q = JobQueue(lambda: FakeLocal(), root=tmp_path, llm=c)
    data = "Id,text\n7,a\n003,b\nx-1,c\n7,d\n".encode("utf-8")
    job = q.submit(data, "input.csv")
    st = q.wait(job["job_id"], timeout=30)
    assert st["status"] == "done", st
    lines = q.output(job["job_id"]).read_text(encoding="utf-8").splitlines()
    assert lines == ["Id,label", "7,Against", "003,Against", "x-1,Against", "7,Against"]
    assert st["summary"]["llm"]["rows_labelled"] == 4 and st["summary"]["llm"]["requests"] == 1
