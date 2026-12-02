"""LLM vote for the hosted hybrid system: a free-tier LLM API labels comments, combined with the local model.

Combination rule (fixed in advance, never tuned on test):
    p = 0.7 * local model probabilities + 0.3 * one-hot(LLM label);  label = argmax p.
Rows the LLM does not return validly (API error, budget or time limit, bad JSON) keep the local model's
probabilities, so the local model alone is the automatic fallback.

The LLM gets the same system prompt as the labelling run (annotation/prompts/compact_system.md: class definitions,
the ten-rule guideline and the output format) and the same JSON input format (a list of {"id", "text"} with short
ids 1..n). Providers: Gemini (``GEMINI_API_KEY``, gemini-3.5-flash-lite, the model family that also labelled the
data) first, Groq (``GROQ_API_KEY``, openai/gpt-oss-120b) as the fallback when Gemini is not configured, reaches
its daily limit or keeps failing. Keys are read from the environment only and never logged.

Limits per file: batches of 20 comments, at most 80 requests, a client-side minimum interval between requests (under
the free-tier rate limits), up to 3 attempts per batch with backoff on 429 / 5xx, and a wall-clock budget
(``TERRALENS_LLM_MAX_SECONDS``, default 360 s) after which the remaining rows keep the local labels.

Usage (from Python):
    from terralens.llm_api import client_from_env, HybridPredictor
    llm = client_from_env()                    # None when no key is set
    hybrid = HybridPredictor(local_predictor, llm)
    proba = hybrid.predict_proba(texts)       # hybrid.last_report: rows sent / labelled by the LLM, requests
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from terralens import LABELS

LOCAL_WEIGHT = 0.7  # fixed rule: 0.7 * local probabilities + 0.3 * one-hot(LLM label)
BATCH_SIZE = 20
MAX_REQUESTS = 80
MAX_ATTEMPTS = 3
DEFAULT_MAX_SECONDS = 360.0
LABEL_FIX = {"favour": "Favour", "favor": "Favour", "against": "Against", "none": "None", "neutral": "None"}
PROMPT_NAME = "llm_system.md"  # copy of annotation/prompts/compact_system.md inside the Space build


@dataclass(frozen=True)
class Provider:
    name: str
    model: str
    env_key: str
    min_interval: float  # seconds between request starts (free-tier rate limit)
    extra: dict = field(default_factory=dict)


PROVIDERS = {
    "gemini": Provider("gemini", "gemini-3.5-flash-lite", "GEMINI_API_KEY", 4.2),
    "groq": Provider("groq", "openai/gpt-oss-120b", "GROQ_API_KEY", 2.0,
                     {"reasoning_effort": "low", "max_completion_tokens": 4000}),
}


class RateLimited(RuntimeError):
    def __init__(self, wait: float):
        super().__init__(f"rate limited, wait {wait:.0f}s")
        self.wait = wait


class DailyLimit(RuntimeError):
    """The provider's daily quota is used up: switch provider for the rest of the file."""


class Transient(RuntimeError):
    """5xx, network error or an answer that is not valid JSON: retry."""


def prompt_path() -> Path:
    """System prompt: ``$TERRALENS_LLM_PROMPT``, else the copy next to this module, else the repo's annotation file."""
    env = os.environ.get("TERRALENS_LLM_PROMPT", "").strip()
    here = Path(__file__).resolve().parent
    for p in ([Path(env)] if env else []) + [here / PROMPT_NAME,
                                              here.parents[1] / "annotation" / "prompts" / "compact_system.md"]:
        if p.is_file():
            return p
    raise FileNotFoundError("LLM system prompt not found (set TERRALENS_LLM_PROMPT)")


def user_message(texts: list[str]) -> str:
    """Same input format as the labelling run: [{"id": "1", "text": ...}, ...]."""
    return json.dumps([{"id": str(i), "text": t} for i, t in enumerate(texts, start=1)], ensure_ascii=False)


def parse_labels(text: str, n: int) -> dict[int, str]:
    """Model answer -> {0-based row: label} for valid entries only (bad, missing or duplicated ids are dropped)."""
    try:
        data = json.loads(text)
    except (ValueError, TypeError) as e:
        raise Transient(f"answer is not JSON: {e}") from e
    entries = data.get("labels") if isinstance(data, dict) else data
    if not isinstance(entries, list):
        raise Transient("answer has no 'labels' list")
    out, seen = {}, set()
    for e in entries:
        if not isinstance(e, dict):
            continue
        sid = str(e.get("id", "")).strip()
        if not sid.isdigit() or not 1 <= int(sid) <= n:
            continue
        i = int(sid) - 1
        label = LABEL_FIX.get(str(e.get("label", "")).strip().lower())
        if i in seen:
            out.pop(i, None)  # duplicated id: trust neither answer
            continue
        seen.add(i)
        if label in LABELS:
            out[i] = label
    return out


def _http_post(url: str, headers: dict, body: dict, timeout: float) -> tuple[int, dict, str]:
    """POST JSON with the standard library; returns (status, headers, text). Network errors -> status 0."""
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers or {}), e.read().decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return 0, {}, f"network error: {type(e).__name__}"


def call_provider(provider: Provider, key: str, system: str, message: str, post=_http_post) -> str:
    """One request; returns the answer text or raises RateLimited / DailyLimit / Transient / RuntimeError."""
    if provider.name == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{provider.model}:generateContent"
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": message}]}],
                "generationConfig": {"temperature": 0, "responseMimeType": "application/json",
                                     "maxOutputTokens": 8192}}
        status, headers, text = post(url, {"x-goog-api-key": key}, body, 120)
    else:
        body = {"model": provider.model, "temperature": 0, "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": message}],
                **provider.extra}
        status, headers, text = post("https://api.groq.com/openai/v1/chat/completions",
                                     {"Authorization": f"Bearer {key}"}, body, 120)
    if status == 429:
        low = text.lower()
        if "perday" in low.replace(" ", "") or "per day" in low or "(rpd)" in low or "(tpd)" in low:
            raise DailyLimit(f"{provider.name} daily limit")
        try:
            wait = float(headers.get("retry-after") or headers.get("Retry-After") or 10)
        except ValueError:
            wait = 10.0
        raise RateLimited(wait + 1)
    if status == 0 or status >= 500:
        raise Transient(f"{provider.name} HTTP {status}")
    if status != 200:
        raise RuntimeError(f"{provider.name} HTTP {status}")  # 400/401/403: key or request problem, do not retry
    j = json.loads(text)
    if provider.name == "gemini":
        cand = (j.get("candidates") or [{}])[0]
        return "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []))
    return j["choices"][0]["message"]["content"]


class LLMClient:
    """Labels a list of texts with the first working provider, inside the request and time budgets."""

    def __init__(self, providers: list[tuple[Provider, str]], batch_size: int = BATCH_SIZE,
                 max_requests: int = MAX_REQUESTS, max_seconds: float = DEFAULT_MAX_SECONDS, post=_http_post,
                 sleep=time.sleep, clock=time.monotonic, system: str | None = None):
        if not providers:
            raise ValueError("no LLM provider configured")
        self.providers = providers
        self.batch_size, self.max_requests, self.max_seconds = batch_size, max_requests, max_seconds
        self.post, self.sleep, self.clock = post, sleep, clock
        self._system = system
        self._last_start = {}

    @property
    def system(self) -> str:
        if self._system is None:
            self._system = prompt_path().read_text(encoding="utf-8")
        return self._system

    def describe(self) -> list[str]:
        return [f"{p.name}:{p.model}" for p, _ in self.providers]

    def _wait_turn(self, provider: Provider) -> None:
        last = self._last_start.get(provider.name)
        if last is not None:
            gap = provider.min_interval - (self.clock() - last)
            if gap > 0:
                self.sleep(gap)
        self._last_start[provider.name] = self.clock()

    def label(self, texts: list[str], progress=None) -> tuple[list[str | None], dict]:
        """One label (or None) per text, and a report: requests, rows labelled, provider per row count, errors.

        ``progress(rows_done, rows_total)`` is called after each batch (rows attempted, labelled or not).
        """
        n = len(texts)
        labels: list[str | None] = [None] * n
        rep = {"rows": n, "rows_labelled": 0, "requests": 0, "by_provider": {}, "errors": [],
               "stopped": None, "seconds": 0.0}
        start = self.clock()
        alive = list(self.providers)
        for b0 in range(0, n, self.batch_size):
            idx = list(range(b0, min(n, b0 + self.batch_size)))
            if rep["requests"] >= self.max_requests:
                rep["stopped"] = rep["stopped"] or "request budget"
                break
            if self.clock() - start > self.max_seconds:
                rep["stopped"] = rep["stopped"] or "time budget"
                break
            if not alive:
                rep["stopped"] = rep["stopped"] or "no provider left"
                break
            got = self._batch([texts[i] for i in idx], alive, rep, start)
            for j, lab in got.items():
                labels[idx[j]] = lab
            if progress is not None:
                progress(idx[-1] + 1, n)
        rep["rows_labelled"] = sum(lab is not None for lab in labels)
        rep["seconds"] = round(self.clock() - start, 1)
        return labels, rep

    def _batch(self, texts: list[str], alive: list, rep: dict, start: float) -> dict[int, str]:
        message = user_message(texts)
        while alive:
            provider, key = alive[0]
            for attempt in range(MAX_ATTEMPTS):
                if rep["requests"] >= self.max_requests or self.clock() - start > self.max_seconds:
                    return {}
                self._wait_turn(provider)
                rep["requests"] += 1
                try:
                    out = parse_labels(call_provider(provider, key, self.system, message, self.post), len(texts))
                    rep["by_provider"][provider.name] = rep["by_provider"].get(provider.name, 0) + len(out)
                    return out
                except RateLimited as e:
                    rep["errors"].append(f"{provider.name}: rate limited")
                    self.sleep(min(e.wait, 30.0))
                except Transient as e:
                    rep["errors"].append(f"{provider.name}: {e}")
                    self.sleep(2.0 * (attempt + 1))
                except DailyLimit as e:
                    rep["errors"].append(str(e))
                    break
                except Exception as e:  # key / request problem: drop this provider
                    rep["errors"].append(f"{provider.name}: {type(e).__name__}: {str(e)[:120]}")
                    break
            alive.pop(0)  # this provider failed MAX_ATTEMPTS times or is unusable: next provider
        return {}


def client_from_env(order: list[str] | None = None, **kw) -> LLMClient | None:
    """Client with every provider whose key is set (Gemini first), or None when no key is set (LLM off).

    ``$TERRALENS_LLM=off`` disables the vote; ``$TERRALENS_LLM_MAX_SECONDS`` sets the time budget."""
    if os.environ.get("TERRALENS_LLM", "").strip().lower() in ("off", "0", "false", "no"):
        return None
    pairs = [(PROVIDERS[name], os.environ.get(PROVIDERS[name].env_key, "").strip())
             for name in (order or ["gemini", "groq"])]
    pairs = [(p, k) for p, k in pairs if k]
    if not pairs:
        return None
    env = os.environ.get("TERRALENS_LLM_MAX_SECONDS", "").strip()
    kw.setdefault("max_seconds", float(env) if env.replace(".", "", 1).isdigit() else DEFAULT_MAX_SECONDS)
    return LLMClient(pairs, **kw)


def combine(local_proba: np.ndarray, llm_labels: list[str | None], local_weight: float = LOCAL_WEIGHT) -> np.ndarray:
    """Fixed rule: local_weight * local + (1 - local_weight) * one-hot(LLM label); rows without a label unchanged."""
    p = np.asarray(local_proba, dtype=float).copy()
    for i, lab in enumerate(llm_labels):
        if lab is not None:
            onehot = np.zeros(len(LABELS))
            onehot[LABELS.index(lab)] = 1.0
            p[i] = local_weight * p[i] + (1.0 - local_weight) * onehot
    return p


class HybridPredictor:
    """Local model first for every row (fast), then the LLM vote; ``last_report`` describes the last call."""

    def __init__(self, local, llm: LLMClient, local_weight: float = LOCAL_WEIGHT):
        self.local, self.llm, self.local_weight = local, llm, local_weight
        self.name = f"hybrid({getattr(local, 'name', 'model')} + LLM vote)"
        self.last_report: dict | None = None

    def predict_proba(self, texts, progress=None) -> np.ndarray:
        """Progress counts the local pass and the LLM pass (rows_total = 2 x rows)."""
        from terralens.inference import call_predict_proba

        texts = list(texts)
        n = len(texts)
        hook = None if progress is None else (lambda d, _t: progress(d, 2 * n))
        local = call_predict_proba(self.local, texts, hook)
        llm_hook = None if progress is None else (lambda d, _t: progress(n + d, 2 * n))
        labels, rep = self.llm.label(texts, progress=llm_hook)
        proba = combine(local, labels, self.local_weight)
        changed = int((np.asarray(proba).argmax(1) != np.asarray(local).argmax(1)).sum())
        rep.update({"providers": self.llm.describe(), "local_weight": self.local_weight,
                    "rows_local_only": n - rep["rows_labelled"], "labels_changed_by_llm": changed})
        self.last_report = rep
        return proba
