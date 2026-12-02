"""Predict stance labels for a CSV of comments and write the submission file ``output_<group_id>.csv``.

Usage:
    python -m terralens.predict --input input.csv --model outputs/models/e3_best_plus_bcd
    python -m terralens.predict --input input.csv --model user/terralens-mmbert --group-id 11 --out-dir .
    python -m terralens.predict --input input.csv --model DIR_A --model DIR_B            # ensemble (mean of probs)
    python -m terralens.predict --text "<one comment>" --model DIR                      # label + 3 probabilities
    python -m terralens.predict --input input.csv --model DIR --limit 50               # dry run on 50 rows

Input: CSV with columns ``Id`` and ``text`` (names matched ignoring case and surrounding spaces; other columns are
ignored). Read as UTF-8 with or without BOM, every cell as an exact string: Ids such as ``007``, ``1e5``,
``12345678901234567890`` or `` 5`` are written back exactly as they were. The delimiter (comma, semicolon or tab) is
detected; ``.xlsx`` is accepted when openpyxl is installed. If the header is exactly ``Id,text`` and a row has more
fields (an unquoted comma inside the comment), the extra fields are joined back into the text (with a warning).

Output: ``<out-dir>/output_<group_id>.csv``, UTF-8 without BOM, header ``Id,label``, one row per input row in the
input order, labels only Favour / Against / None. Duplicate Ids are kept (with a warning). Empty or whitespace-only
text (also text that is empty after cleaning, e.g. only a link) gets ``None`` (with a warning count).
After writing, input and output are re-read and compared (row count, Id sequence, labels); if any check fails the
output file is deleted and the command exits with status 1. An output file left by an earlier run is removed before
predicting, so a failed run never leaves an old file behind. ``--limit N`` writes ``output_<gid>_limitN.csv`` so a
partial file can never be mistaken for the submission.

No logit offsets are applied unless ``--apply-offsets`` is given (a warning is printed if a model card has any).
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

from terralens import LABELS

OUTPUT_HEADER = ["Id", "label"]
EMPTY_LABEL = "None"
BOM = b"\xef\xbb\xbf"


class SubmissionError(RuntimeError):
    """The output file failed a check (it has been deleted)."""


# ------------------------------------------------------------------------------------------------ input / output


def _match_column(columns, name: str) -> str:
    hits = [c for c in columns if str(c).strip().lower() == name.lower()]
    if not hits:
        raise ValueError(f"input has no '{name}' column (found columns: {[str(c) for c in columns]}); "
                         f"the input must have the columns Id and text")
    if len(hits) > 1:
        raise ValueError(f"input has several columns that match '{name}': {hits}")
    return hits[0]


DELIMITERS = ",;\t"


def sniff_delimiter(sample: str) -> str:
    """Comma, semicolon or tab. First the header line: the delimiter that splits it into cells named Id and text
    (comments full of semicolons cannot fool this); else csv.Sniffer on the start of the file; else comma."""
    first = sample.splitlines()[0] if sample else ""
    for d in DELIMITERS:
        cells = {c.strip().strip('"').strip().lower() for c in first.split(d)}
        if {"id", "text"} <= cells:
            return d
    try:
        return csv.Sniffer().sniff(sample, delimiters=DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_xlsx(path: Path) -> list[list[str]]:
    try:
        import openpyxl  # noqa: F401
    except ImportError as e:
        raise ValueError(f"{path} is an Excel file; install openpyxl (pip install openpyxl) or save it as CSV") from e
    df = pd.read_excel(path, dtype=str, header=None, keep_default_na=False, na_filter=False, engine="openpyxl")
    return [[("" if v is None else str(v)) for v in row] for row in df.itertuples(index=False)]


def _read_rows(path: Path) -> tuple[list[list[str]], str]:
    """All rows (header first) as lists of exact strings, and the delimiter used ("xlsx" for Excel)."""
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        return _read_xlsx(path), "xlsx"
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as e:
        raise ValueError(f"{path} is not valid UTF-8 ({e}); save it as UTF-8 and run again") from e
    delim = sniff_delimiter(text[:65536])
    rows = [r for r in csv.reader(io.StringIO(text, newline=""), delimiter=delim) if r]  # blank lines skipped
    return rows, delim


def read_input(path: str | Path) -> pd.DataFrame:
    """Read ``Id`` and ``text`` as exact strings, every row, in file order. Returns columns ``Id``, ``text``.

    The delimiter (comma, semicolon or tab) is detected with csv.Sniffer; ``.xlsx`` is read with openpyxl if it is
    installed. Rows shorter than the header are padded with empty cells; trailing empty cells beyond the header are
    ignored. When the header is exactly ``Id`` and ``text`` and a row has more fields (an unquoted delimiter inside
    the comment), the extra fields are joined back into the text with the delimiter, and the number of such rows is
    stored in ``df.attrs["joined_rows"]`` (reported as a warning). With any other header such a row is an error.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"input file {path} not found")
    rows, delim = _read_rows(path)
    if not rows:
        raise ValueError(f"{path} is empty; the input must have the columns Id and text")
    header, body = rows[0], rows[1:]
    id_col, text_col = _match_column(header, "Id"), _match_column(header, "text")
    i_id, i_text = header.index(id_col), header.index(text_col)
    simple = [h.strip().lower() for h in header] == ["id", "text"]
    width, joined = len(header), 0
    ids, texts = [], []
    for n, row in enumerate(body, start=2):
        if len(row) > width:
            if simple and any(c != "" for c in row[width:]):
                sep = "," if delim == "xlsx" else delim
                extra = row[1:]
                while len(extra) > 1 and extra[-1] == "":  # trailing empty fields are not part of the text
                    extra.pop()
                row = [row[0], sep.join(extra)]
                joined += 1
            elif any(c != "" for c in row[width:]):
                raise ValueError(f"{path}: line {n} has {len(row)} fields but the header has {width}; quote the "
                                 f"text field or use the header Id,text")
            row = row[:width]
        row = row + [""] * (width - len(row))
        ids.append(row[i_id])
        texts.append(row[i_text])
    out = pd.DataFrame({"Id": ids, "text": texts}, dtype=object)
    out.attrs.update({"joined_rows": joined, "delimiter": delim})
    return out


def write_predictions(ids, labels, out_path: str | Path) -> Path:
    """Write ``Id,label`` (UTF-8, no BOM) in the given order. Labels must be Favour / Against / None.

    Duplicate Ids are allowed (rows are never removed); the caller warns about them.
    """
    ids, labels = [str(i) for i in ids], list(labels)
    if len(ids) != len(labels):
        raise ValueError(f"{len(ids)} ids but {len(labels)} labels")
    bad = sorted({str(lab) for lab in labels} - set(LABELS))
    if bad:
        raise ValueError(f"Predictions contain labels outside {LABELS}: {bad}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(OUTPUT_HEADER)
        w.writerows(zip(ids, labels))
    return out_path


def check_output(input_ids: list[str], out_path: str | Path) -> list[str]:
    """Problems with the written file (empty list = all checks passed)."""
    out_path = Path(out_path)
    problems = []
    raw = out_path.read_bytes()
    if raw.startswith(BOM):
        problems.append("output starts with a UTF-8 BOM")
    out = pd.read_csv(out_path, encoding="utf-8", dtype=str, keep_default_na=False, na_filter=False,
                      index_col=False)
    if list(out.columns) != OUTPUT_HEADER:
        problems.append(f"header is {list(out.columns)}, expected {OUTPUT_HEADER}")
        return problems
    if len(out) != len(input_ids):
        problems.append(f"output has {len(out)} rows, input has {len(input_ids)}")
    out_ids = out["Id"].tolist()
    if out_ids != list(input_ids):
        first = next((i for i, (a, b) in enumerate(zip(input_ids, out_ids)) if a != b), min(len(out_ids),
                                                                                         len(input_ids)))
        problems.append(f"Id sequence differs from the input (first difference at row {first + 1})")
    labels = out["label"].tolist()
    n_empty = sum(1 for lab in labels if lab == "")
    if n_empty:
        problems.append(f"{n_empty} empty labels")
    bad = sorted({lab for lab in labels if lab not in LABELS and lab != ""})
    if bad:
        problems.append(f"labels outside {LABELS}: {bad}")
    return problems


def output_path(out_dir: str | Path, group_id: int, limit: int | None = None) -> Path:
    name = f"output_{group_id}" + (f"_limit{limit}" if limit else "") + ".csv"
    return Path(out_dir) / name


# ------------------------------------------------------------------------------------------------ prediction


def predict_texts(predictor, texts, progress=None) -> tuple[list[str], list[int]]:
    """Labels for raw texts; texts empty after ``model_text`` get ``None`` without running the model.

    ``progress(rows_done, rows_total)``, if given, is called as batches finish (rows_total = len(texts); empty
    texts count as done at once). Returns (labels, positions of texts that were empty after cleaning).
    """
    from terralens.inference import call_predict_proba, predict_labels_from_proba
    from terralens.preprocess import model_text

    texts = list(texts)
    cleaned = [model_text(t) for t in texts]
    empty = [i for i, t in enumerate(cleaned) if not t.strip()]
    keep = [i for i, t in enumerate(cleaned) if t.strip()]
    labels = [EMPTY_LABEL] * len(texts)
    n, n_empty = len(texts), len(empty)
    hook = None
    if progress is not None:
        progress(n_empty, n)

        def hook(done, total):  # model rows -> all rows
            progress(n_empty + round(done * len(keep) / total) if total else n_empty, n)
    if keep:
        proba = call_predict_proba(predictor, [texts[i] for i in keep], hook)
        for i, lab in zip(keep, predict_labels_from_proba(proba)):
            labels[i] = lab
    return labels, empty


def language_of(text: str) -> str:
    """Sanity-print language: 'hi', 'bn', 'en' or 'other' (rule-based, emojis removed)."""
    import emoji

    from terralens.language import detect_language
    from terralens.preprocess import clean_text

    return detect_language(clean_text(emoji.replace_emoji(text or "", " ")))


def run_file(predictor, input_path, out_dir=".", group_id: int = 11, limit: int | None = None,
             progress=None) -> dict:
    """Predict a whole file, write and verify ``output_<group_id>.csv``. Raises SubmissionError on a failed check.

    ``progress(rows_done, rows_total)`` is passed to ``predict_texts`` (the web app's job progress).
    """
    t0 = time.time()
    df = read_input(input_path)
    n_total = len(df)
    attrs = dict(df.attrs)
    if limit:
        df = df.head(limit).reset_index(drop=True)
    ids, texts = df["Id"].tolist(), df["text"].tolist()
    dup = Counter(ids)
    dups = {i: c for i, c in dup.items() if c > 1}
    blank_raw = sum(1 for t in texts if not t.strip())
    joined = int(attrs.get("joined_rows", 0))

    out = output_path(out_dir, group_id, limit)
    if out.exists():  # never leave an older file behind that could be mistaken for this run's output
        print(f"Removing the previous {out} before predicting", flush=True)
        out.unlink()
    labels, empty = predict_texts(predictor, texts, progress=progress)
    try:
        write_predictions(ids, labels, out)
        expected = read_input(input_path)["Id"].tolist()
        if limit:
            expected = expected[:limit]
        problems = check_output(expected, out)
    except Exception:
        out.unlink(missing_ok=True)
        raise
    if problems:
        out.unlink(missing_ok=True)
        raise SubmissionError("output failed the checks and was deleted: " + "; ".join(problems))
    seconds = time.time() - t0
    langs = [language_of(t) for t in texts]
    by_lang = {}
    for lang, lab in zip(langs, labels):
        by_lang.setdefault(lang, Counter())[lab] += 1
    return {
        "output": str(out), "rows": len(ids), "rows_in_file": n_total, "seconds": round(seconds, 2),
        "rows_per_second": round(len(ids) / seconds, 2) if seconds > 0 else None,
        "label_counts": {lab: labels.count(lab) for lab in LABELS},
        "label_counts_by_language": {k: {lab: v[lab] for lab in LABELS} for k, v in sorted(by_lang.items())},
        "duplicate_ids": dups, "empty_text_rows": blank_raw, "empty_after_cleaning_rows": len(empty) - blank_raw,
        "joined_rows": joined, "delimiter": attrs.get("delimiter", ","),
        "checks_passed": True,
    }


def print_report(rep: dict, load_seconds: float, model_name: str) -> None:
    print(f"\nModel: {model_name} (loaded in {load_seconds:.1f} s)")
    print(f"Wrote {rep['output']}")
    limited = f" (first {rep['rows']} of {rep['rows_in_file']}: --limit)" if rep["rows"] != rep["rows_in_file"] else ""
    print(f"Rows: {rep['rows']}{limited}; runtime {rep['seconds']:.1f} s; {rep['rows_per_second']} rows/s")
    print("Labels: " + ", ".join(f"{k} {v}" for k, v in rep["label_counts"].items()))
    print("Labels by detected language (rule-based, sanity check only):")
    for lang, c in rep["label_counts_by_language"].items():
        print(f"  {lang:<6} n={sum(c.values()):<5} " + ", ".join(f"{k} {v}" for k, v in c.items()))
    if rep["duplicate_ids"]:
        shown = list(rep["duplicate_ids"].items())[:10]
        print(f"WARNING: {len(rep['duplicate_ids'])} duplicate Ids, all rows kept: {shown}"
              + (" ..." if len(rep["duplicate_ids"]) > 10 else ""))
    if rep.get("joined_rows"):
        print(f"WARNING: {rep['joined_rows']} rows had more fields than the header Id,text; the extra fields were "
              f"joined back into the text with {rep.get('delimiter', ',')!r}")
    if rep["empty_text_rows"]:
        print(f"WARNING: {rep['empty_text_rows']} rows with empty or whitespace-only text -> labelled None")
    if rep["empty_after_cleaning_rows"]:
        print(f"WARNING: {rep['empty_after_cleaning_rows']} rows empty after cleaning (only links / @mentions) "
              f"-> labelled None")
    print("Checks passed: row count, Id sequence (exact strings, same order), header Id,label, no BOM, "
          "labels in {Favour, Against, None}, no empty labels.")


# ------------------------------------------------------------------------------------------------ CLI


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m terralens.predict", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="CSV with columns Id and text")
    src.add_argument("--text", help="predict a single comment and print the label and probabilities")
    p.add_argument("--model", action="append", required=True,
                   help="model folder or Hub repo id (user/name); repeat for an ensemble; a folder with "
                        "ensemble.json loads that ensemble")
    p.add_argument("--group-id", type=int, default=11, help="group number used in the output name (default 11)")
    p.add_argument("--out-dir", default=".", help="folder for output_<group_id>.csv (default: current folder)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--cpu-dtype", choices=["float32", "bfloat16"], default="float32",
                   help="QLoRA base model dtype on CPU (default float32)")
    p.add_argument("--limit", type=int, default=None,
                   help="dry run on the first N rows; writes output_<gid>_limitN.csv, not the submission file")
    p.add_argument("--apply-offsets", action="store_true",
                   help="apply logit offsets from model cards (off by default; the final system uses none)")
    p.add_argument("--seed", type=int, default=42, help="torch seed (prediction is deterministic anyway)")
    args = p.parse_args(argv)
    if args.group_id < 0:
        p.error("--group-id must be a non-negative integer")
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be >= 1")
    if args.batch_size < 1:
        p.error("--batch-size must be >= 1")
    return args


def _utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv=None) -> int:
    _utf8_stdout()
    args = parse_args(argv)
    import torch

    from terralens.inference import load_predictor

    torch.manual_seed(args.seed)
    t0 = time.time()
    try:
        predictor = load_predictor(args.model, device=args.device, batch_size=args.batch_size,
                                   apply_offsets=args.apply_offsets, cpu_dtype=args.cpu_dtype)
    except (ValueError, OSError) as e:
        print(f"ERROR: could not load the model: {e}", file=sys.stderr)
        return 1
    load_seconds = time.time() - t0
    if args.text is not None:
        from terralens.preprocess import model_text

        if not model_text(args.text).strip():
            print(f"label: {EMPTY_LABEL} (empty text after cleaning; model not run)")
            return 0
        proba = predictor.predict_proba([args.text])[0]
        print(f"label: {LABELS[int(proba.argmax())]}")
        for lab, pr in zip(LABELS, proba):
            print(f"  P({lab}) = {pr:.4f}")
        return 0
    try:
        rep = run_file(predictor, args.input, args.out_dir, args.group_id, args.limit)
    except (SubmissionError, ValueError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print_report(rep, load_seconds, getattr(predictor, "name", "model"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
