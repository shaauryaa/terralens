"""Check the delivery path on the adversarial mock file and record it in results/<exp-id>.json.

Two paths are run with the same loaded model on outputs/mock/input.csv (made by scripts/make_mock_input.py):
    cli   terralens.predict.run_file, the code behind ``python -m terralens.predict``
    app   the web app's job flow (deploy/space/app/main.py) through FastAPI's TestClient: POST /api/predict-file,
          poll GET /api/jobs/<id> until done, GET /api/jobs/<id>/download, i.e. the full request path (upload,
          parsing, background prediction, checks, CSV download) without the network

``--threads 2`` limits torch to 2 CPU threads, like the free Hugging Face Space (2 vCPU); the result is written to
results/delivery_check_<model>_t2.json.

For each path the written file is checked independently of the predictor's own checks: the output Ids are compared,
as exact strings and in order, with the raw input Ids (read with the csv module) and with the Ids in gold.csv; the
header must be Id,label, there must be no BOM and every label must be Favour, Against or None. The app's file must
be byte-identical to the command-line file. Timings are LOCAL CPU timings on the machine that runs this script;
they are not a measurement of the hosted app (objective O7 on the hosting platform stays "not measured yet").

No accuracy is recorded here: the mock comments may be in the model's training data (the safety-net model was
trained on all labelled comments), so a score on them is not an evaluation.

Usage:
    python scripts/check_delivery.py --model outputs/models/cv_mmbert_r0_safetynet
    python scripts/check_delivery.py --model outputs/models/tiny/e3_best_plus_bcd_dryrun64 --limit 40
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "deploy" / "space"))

from terralens import LABELS  # noqa: E402

SEED = 42
BOM = b"\xef\xbb\xbf"
MOCK_DIR = ROOT / "outputs" / "mock"


def raw_ids(path: Path, column: str = "Id") -> list[str]:
    """Ids exactly as written in a CSV file (BOM removed, no stripping or type conversion)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    j = next(k for k, h in enumerate(header) if h.lower() == column.lower())
    return [r[j] if j < len(r) else "" for r in rows[1:]]


def check_output_bytes(data: bytes, expected_ids: list[str]) -> dict:
    """Independent checks of an output_<gid>.csv file given as bytes."""
    text = data.decode("utf-8")
    rows = list(csv.reader(io.StringIO(text, newline="")))
    header, body = (rows[0], rows[1:]) if rows else ([], [])
    ids = [r[0] if r else "" for r in body]
    labels = [r[1] if len(r) > 1 else "" for r in body]
    first_diff = next((i for i, (a, b) in enumerate(zip(expected_ids, ids)) if a != b), None)
    if first_diff is None and len(ids) != len(expected_ids):
        first_diff = min(len(ids), len(expected_ids))
    n_same = sum(1 for a, b in zip(expected_ids, ids) if a == b)
    return {
        "rows_in": len(expected_ids), "rows_out": len(ids),
        "ids_identical_in_order": ids == expected_ids,
        "ids_preserved_pct": round(100.0 * n_same / len(expected_ids), 2) if expected_ids else None,
        "first_id_difference_row": None if first_diff is None else first_diff + 1,
        "header_ok": header == ["Id", "label"], "no_bom": not data.startswith(BOM),
        "labels_valid": all(lab in LABELS for lab in labels),
        "label_counts": {lab: labels.count(lab) for lab in LABELS},
    }


def passed(check: dict) -> bool:
    return all(check[k] for k in ("ids_identical_in_order", "header_ok", "no_bom", "labels_valid")) \
        and check["rows_in"] == check["rows_out"]


def environment() -> dict:
    from terralens.reporting import environment as env

    out = env()
    out["processor"] = platform.processor()
    try:
        import torch

        out["torch_threads"] = torch.get_num_threads()
    except ImportError:
        pass
    return out


def run(model: str, input_path: Path, gold_path: Path | None, limit: int | None, batch_size: int,
        threads: int | None = None) -> dict:
    import torch
    from fastapi.testclient import TestClient

    from terralens.inference import load_predictor
    from terralens.predict import run_file
    from terralens.serving import set_cpu_threads

    torch.manual_seed(SEED)
    threads = set_cpu_threads(threads)
    src = input_path
    work = Path(tempfile.mkdtemp(prefix="terralens_delivery_"))
    if limit:  # dry run: first N rows of the input as a separate file, so both paths see the same rows
        with open(input_path, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        src = work / "input.csv"
        with open(src, "w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows(rows[: limit + 1])
    expected = raw_ids(src)
    gold_ids = raw_ids(gold_path)[: len(expected)] if gold_path and gold_path.exists() else None

    t0 = time.time()
    predictor = load_predictor([model], device="cpu", batch_size=batch_size)
    load_s = time.time() - t0

    t0 = time.time()
    rep = run_file(predictor, src, work / "cli", 11)
    cli_s = time.time() - t0
    cli_bytes = Path(rep["output"]).read_bytes()
    cli = check_output_bytes(cli_bytes, expected)

    from app.main import create_app

    client = TestClient(create_app(predictor=predictor))
    t0 = time.time()
    sub = client.post("/api/predict-file", files={"file": ("input.csv", src.read_bytes(), "text/csv")},
                      data={"group_id": "11"})
    if sub.status_code != 202:
        raise SystemExit(f"/api/predict-file returned {sub.status_code}: {sub.text[:300]}")
    job_id = sub.json()["job_id"]
    polls, last = 0, {}
    while True:  # poll the job as the web page does
        last = client.get(f"/api/jobs/{job_id}").json()
        polls += 1
        if last["status"] in ("done", "error"):
            break
        time.sleep(0.5)
    if last["status"] != "done":
        raise SystemExit(f"job failed: {last.get('error')}")
    resp = client.get(f"/api/jobs/{job_id}/download")
    app_s = time.time() - t0
    if resp.status_code != 200:
        raise SystemExit(f"/api/jobs/{job_id}/download returned {resp.status_code}: {resp.text[:300]}")
    app = check_output_bytes(resp.content, expected)
    summary = json.loads(resp.headers.get("X-TerraLens-Summary", "{}"))

    def block(check, seconds, extra=None):
        out = dict(check)
        out["seconds"] = round(seconds, 1)
        out["rows_per_second"] = round(check["rows_out"] / seconds, 2) if seconds > 0 else None
        out["ids_match_gold_file"] = None if gold_ids is None else check["ids_identical_in_order"] and \
            expected == gold_ids
        out["passed"] = passed(check)
        out.update(extra or {})
        return out

    n = len(expected)
    dup = sum(1 for i in set(expected) if expected.count(i) > 1)
    return {
        "config": {"model": model, "input": str(input_path.relative_to(ROOT) if input_path.is_relative_to(ROOT)
                                                 else input_path),
                   "rows": n, "limit": limit, "group_id": 11, "device": "cpu", "batch_size": batch_size,
                   "cpu_threads": threads, "seed": SEED},
        "input_properties": {"duplicate_id_values": dup, "empty_text_rows": rep["empty_text_rows"],
                             "empty_after_cleaning_rows": rep["empty_after_cleaning_rows"],
                             "id_forms": "leading zeros, >int64 integers, float-like, strings, leading space, "
                                         "negative, decimal (scripts/make_mock_input.py)"},
        "model_load_seconds": round(load_s, 1),
        "cli": block(cli, cli_s),
        "app_local": block(app, app_s, {"status_code": resp.status_code, "route": "POST /api/predict-file (job) "
                                        "-> GET /api/jobs/<id> polled every 0.5 s -> GET /api/jobs/<id>/download",
                                        "job_status_polls": polls, "job_rows_done": last.get("rows_done"),
                                        "summary_header_checks_passed": summary.get("checks_passed"),
                                        "identical_to_cli_file": resp.content == cli_bytes}),
        "o6_ids_preserved_pct": min(cli["ids_preserved_pct"] or 0, app["ids_preserved_pct"] or 0),
        "o6_met": passed(cli) and passed(app) and resp.content == cli_bytes,
        "o7_local_cpu_seconds_1000_rows_equivalent": round(app_s * 1000 / n, 1) if n else None,
        "o7_note": "LOCAL CPU timing of /api/predict-file via TestClient on this machine (model already loaded); "
                   "the hosted app's timing is not measured yet.",
        "accuracy_note": "No accuracy is recorded: the mock comments can be in the model's training data.",
        "environment": environment(),
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="model folder (with model_card.json) or Hub repo id")
    p.add_argument("--input", type=Path, default=MOCK_DIR / "input.csv")
    p.add_argument("--gold", type=Path, default=MOCK_DIR / "gold.csv", help="only its Id column is used")
    p.add_argument("--exp-id", default=None, help="default delivery_check_<model folder name>")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--threads", type=int, default=None,
                   help="torch CPU threads (default: every core); 2 mimics the free Space (2 vCPU)")
    p.add_argument("--limit", type=int, default=None, help="dry run on the first N rows; nothing is written to "
                                                           "results/")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if not args.input.exists():
        raise SystemExit(f"{args.input} not found; run python scripts/make_mock_input.py first")
    res = run(args.model, args.input, args.gold, args.limit, args.batch_size, args.threads)
    for path in ("cli", "app_local"):
        b = res[path]
        print(f"{path:<10} rows {b['rows_out']}/{b['rows_in']}  Ids identical in order: {b['ids_identical_in_order']}"
              f"  header {b['header_ok']}  no BOM {b['no_bom']}  labels valid {b['labels_valid']}"
              f"  {b['seconds']} s ({b['rows_per_second']} rows/s)  passed {b['passed']}")
    print(f"app file identical to cli file: {res['app_local']['identical_to_cli_file']}; O6 met: {res['o6_met']}")
    if args.limit:
        print("dry run (--limit): nothing written to results/")
        return
    from terralens.reporting import write_result

    exp_id = args.exp_id or f"delivery_check_{Path(args.model).name}" + (f"_t{args.threads}" if args.threads else "")
    print(f"wrote {write_result(exp_id, res)}")


if __name__ == "__main__":
    main()
