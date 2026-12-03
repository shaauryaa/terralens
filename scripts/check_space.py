"""Check the hosted TerraLens web app end to end (and wake it up before a presentation).

Calls GET /api/health (waiting while a sleeping Space starts and the model loads), POST /api/classify on one comment
and the file job flow (POST /api/predict-file, poll GET /api/jobs/<id>, GET /api/jobs/<id>/download) on an input
file, times each call, saves the returned output_<group_id>.csv and runs the same
checks as the command line on it (header Id,label; every Id in the input order; labels Favour/Against/None). With
--local-model it also runs ``python -m terralens.predict``'s code locally on the same file and model and reports how
many labels differ (0 expected when the Space hosts the same model).

Usage:
    python scripts/check_space.py --space USER/terralens --input outputs/mock/input.csv
    python scripts/check_space.py --url http://127.0.0.1:7860 --input outputs/mock/input.csv \
        --local-model outputs/models/cv_mmbert_r0_safetynet
    python scripts/check_space.py --url http://127.0.0.1:7860 --limit 20      # only the first 20 rows
    python scripts/check_space.py --url https://<app> --local-model USER/terralens-mmbert-r5 \\
        --out-dir outputs/space_check_azure --results-json results/hosted_check_azure.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_space import space_url  # noqa: E402

SEED = 42  # no randomness here; kept for the project convention

EXAMPLE = "हर साल गर्मी बढ़ रही है, जलवायु परिवर्तन को अब गंभीरता से लेना होगा।"


def wait_for_health(client, base: str, wait_seconds: int) -> dict:
    t0 = time.time()
    last = None
    while True:
        try:
            r = client.get(f"{base}/api/health", timeout=30)
            last = f"{r.status_code} {r.text[:200]}"
            if r.status_code == 200:
                return r.json()
        except Exception as e:  # a sleeping Space may refuse or time out while it starts
            last = f"{type(e).__name__}: {e}"
        if time.time() - t0 > wait_seconds:
            raise SystemExit(f"health check failed after {wait_seconds} s: {last}")
        print(f"  not ready yet ({last}); retrying in 10 s", flush=True)
        time.sleep(10)


def subset_input(path: Path, limit: int | None, work: Path) -> Path:
    """The input file, or its first ``limit`` data rows written as a new CSV (Id and text only)."""
    if not limit:
        return path
    from terralens.predict import read_input

    df = read_input(path).head(limit)
    out = work / "input.csv"
    df[["Id", "text"]].to_csv(out, index=False, encoding="utf-8")
    return out


def results_record(report: dict, experiment_id: str, timestamp: str, source: str) -> dict:
    """The check report as a results/ file: experiment id, timestamp and the hosted timing of the file job."""
    health, summary = report.get("health") or {}, report.get("summary") or {}
    return {
        "experiment_id": experiment_id,
        "timestamp": timestamp,
        "seed": SEED,
        "source": source,
        "base_url": report.get("base_url"),
        "input": report.get("input"),
        "model": health.get("model"),
        "cpu_threads": health.get("cpu_threads"),
        "llm": health.get("llm"),
        "rows": summary.get("rows"),
        "predict_file_seconds": report.get("predict_file_seconds"),
        "server_seconds": summary.get("seconds"),
        "classify_seconds": report.get("classify_seconds"),
        "model_load_seconds": health.get("load_seconds"),
        "checks_passed": bool(summary.get("checks_passed")) and not report.get("problems"),
        "label_differences_vs_local": report.get("label_differences_vs_local"),
        "report": report,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--space", help="Hugging Face Space id USER/NAME")
    g.add_argument("--url", help="base URL of the app, e.g. http://127.0.0.1:7860")
    ap.add_argument("--input", default="outputs/mock/input.csv", help="input.csv with Id and text")
    ap.add_argument("--group-id", type=int, default=11)
    ap.add_argument("--out-dir", default="outputs/space_check", help="where the returned file is saved")
    ap.add_argument("--local-model", help="model folder or Hub id: also predict locally and compare labels")
    ap.add_argument("--limit", type=int, help="send only the first N rows")
    ap.add_argument("--wait", type=int, default=600, help="seconds to wait for a sleeping Space (default 600)")
    ap.add_argument("--results-json", type=Path,
                    help="also write the hosted timing as a results file, e.g. results/hosted_check_azure.json")
    args = ap.parse_args(argv)

    import httpx

    from terralens.predict import check_output, read_input

    base = (args.url or space_url(args.space)).rstrip("/")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="terralens_check_"))
    src = subset_input(Path(args.input), args.limit, work)
    report = {"base_url": base, "input": str(args.input), "limit": args.limit}
    ok = True
    with httpx.Client(follow_redirects=True) as client:
        t0 = time.time()
        health = wait_for_health(client, base, args.wait)
        report["health"] = health
        report["health_seconds"] = round(time.time() - t0, 2)
        print(f"Health: {health['status']}, model {health['model']}, version {health['version']} "
              f"({report['health_seconds']} s)")

        t0 = time.time()
        r = client.post(f"{base}/api/classify", json={"text": EXAMPLE}, timeout=120)
        report["classify_seconds"] = round(time.time() - t0, 2)
        r.raise_for_status()
        c = r.json()
        print(f"Classify: {c['label']} {c['probabilities']} ({report['classify_seconds']} s)")

        t0 = time.time()
        with open(src, "rb") as f:  # background job: submit, poll, download (as the web page does)
            r = client.post(f"{base}/api/predict-file", files={"file": (src.name, f, "text/csv")},
                            data={"group_id": str(args.group_id)}, timeout=300)
        if r.status_code != 202:
            print(f"predict-file failed: {r.status_code} {r.text[:500]}", file=sys.stderr)
            return 1
        job = r.json()
        last_print = 0.0
        while job["status"] not in ("done", "error"):
            time.sleep(3)
            job = client.get(f"{base}/api/jobs/{job['job_id']}", timeout=60).json()
            if time.time() - last_print > 30:
                print(f"  job {job['status']}: {job['rows_done']}/{job['rows_total']} rows, ETA "
                      f"{job.get('eta_seconds')} s", flush=True)
                last_print = time.time()
        if job["status"] != "done":
            print(f"predict-file job failed: {job.get('error')}", file=sys.stderr)
            return 1
        r = client.get(f"{base}/api/jobs/{job['job_id']}/download", timeout=300)
        report["predict_file_seconds"] = round(time.time() - t0, 2)
        if r.status_code != 200:
            print(f"download failed: {r.status_code} {r.text[:500]}", file=sys.stderr)
            return 1
    summary = json.loads(r.headers.get("X-TerraLens-Summary", "{}"))
    out = out_dir / f"output_{args.group_id}.csv"
    out.write_bytes(r.content)
    report["summary"] = summary
    problems = check_output(read_input(src)["Id"].tolist(), out)
    report["problems"] = problems
    print(f"Predict file: {summary.get('rows')} rows in {report['predict_file_seconds']} s (server "
          f"{summary.get('seconds')} s); labels {summary.get('label_counts')}; saved {out}")
    print("Checks: " + ("passed" if not problems else "FAILED: " + "; ".join(problems)))
    ok &= not problems

    if args.local_model:
        import pandas as pd

        from terralens.inference import load_predictor
        from terralens.predict import run_file

        pred = load_predictor([args.local_model], device="cpu")
        rep = run_file(pred, src, work, args.group_id)
        local = pd.read_csv(rep["output"], dtype=str, keep_default_na=False)["label"].tolist()
        remote = pd.read_csv(out, dtype=str, keep_default_na=False)["label"].tolist()
        diff = sum(a != b for a, b in zip(local, remote)) + abs(len(local) - len(remote))
        report["label_differences_vs_local"] = diff
        print(f"Local run with {args.local_model}: {diff} labels differ from the app")
        ok &= diff == 0
    (out_dir / "check_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Report: {out_dir / 'check_report.json'}")
    if args.results_json:
        rec = results_record(report, args.results_json.stem, time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                             str(out_dir / "check_report.json"))
        args.results_json.parent.mkdir(parents=True, exist_ok=True)
        args.results_json.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Results file: {args.results_json}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
