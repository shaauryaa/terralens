"""Submission path: input reading, output writing and checks, and the predict command."""

import random
import time

import pandas as pd
import pytest

from terralens import LABELS
from terralens import predict as P

AWKWARD_IDS = ["007", "1e5", "12345678901234567890", "abc-1", " 5", "5 ", "0", "-3", "1.50", "NaN", "None", "null",
               "#N/A", "١٢", "x,y", 'q"uote', "TRUE"]


def write_csv(path, header, rows, bom=True):
    df = pd.DataFrame(rows, columns=header)
    df.to_csv(path, index=False, encoding="utf-8-sig" if bom else "utf-8")
    return path


def read_out(path):
    return pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False, na_filter=False)


# ------------------------------------------------------------------------------------------------ write / check


def test_write_predictions_header_order_and_no_bom(tmp_path):
    out = P.write_predictions(["b", "a", "c"], ["Favour", "Against", "None"], tmp_path / "sub" / "pred.csv")
    assert out.read_bytes().startswith(b"Id,label\n")
    df = read_out(out)
    assert list(df.columns) == ["Id", "label"]
    assert df["Id"].tolist() == ["b", "a", "c"]
    assert df["label"].tolist() == ["Favour", "Against", "None"]


@pytest.mark.parametrize("bad", ["favor", "Favor", "FAVOUR", "favour", "neutral", ""])
def test_write_predictions_rejects_bad_labels(tmp_path, bad):
    with pytest.raises(ValueError, match="outside"):
        P.write_predictions(["a"], [bad], tmp_path / "p.csv")


def test_write_predictions_keeps_duplicate_ids(tmp_path):
    out = P.write_predictions(["a", "a"], ["Favour", "None"], tmp_path / "p.csv")
    assert read_out(out)["Id"].tolist() == ["a", "a"]


def test_check_output_finds_each_problem(tmp_path):
    good = P.write_predictions(["1", "2"], ["None", "Favour"], tmp_path / "g.csv")
    assert P.check_output(["1", "2"], good) == []
    assert any("rows" in p for p in P.check_output(["1", "2", "3"], good))
    assert any("Id sequence" in p for p in P.check_output(["2", "1"], good))
    (tmp_path / "b.csv").write_bytes(b"\xef\xbb\xbfId,label\n1,None\n")
    assert any("BOM" in p for p in P.check_output(["1"], tmp_path / "b.csv"))
    (tmp_path / "h.csv").write_text("id,label\n1,None\n", encoding="utf-8")
    assert any("header" in p for p in P.check_output(["1"], tmp_path / "h.csv"))
    (tmp_path / "l.csv").write_text("Id,label\n1,Favor\n2,\n", encoding="utf-8")
    probs = P.check_output(["1", "2"], tmp_path / "l.csv")
    assert any("empty labels" in p for p in probs) and any("outside" in p for p in probs)


def test_output_name(tmp_path):
    assert P.output_path(tmp_path, 11).name == "output_11.csv"
    assert P.output_path(tmp_path, 11, limit=5).name == "output_11_limit5.csv"


# ------------------------------------------------------------------------------------------------ reading input


@pytest.mark.parametrize("header", [["Id", "text"], [" ID ", " Text "], ["id", "TEXT"], ["iD", "text "]])
@pytest.mark.parametrize("bom", [True, False])
def test_read_input_column_variants_and_bom(tmp_path, header, bom):
    path = write_csv(tmp_path / "in.csv", header, [["007", "hello"], ["1e5", "world"]], bom=bom)
    df = P.read_input(path)
    assert list(df.columns) == ["Id", "text"]
    assert df["Id"].tolist() == ["007", "1e5"]
    assert df["text"].tolist() == ["hello", "world"]


def test_read_input_ignores_extra_columns(tmp_path):
    path = write_csv(tmp_path / "in.csv", ["lang", "Id", "extra", "text"],
                     [["hi", "1", "x", "a"], ["bn", "2", "y", "b"]])
    df = P.read_input(path)
    assert list(df.columns) == ["Id", "text"] and df["text"].tolist() == ["a", "b"]


@pytest.mark.parametrize("header,missing", [(["Id", "comment"], "text"), (["ident", "text"], "Id")])
def test_read_input_missing_column_fails_clearly(tmp_path, header, missing):
    path = write_csv(tmp_path / "in.csv", header, [["1", "a"]])
    with pytest.raises(ValueError, match=f"no '{missing}' column"):
        P.read_input(path)


def test_read_input_awkward_ids_exact(tmp_path):
    path = write_csv(tmp_path / "in.csv", ["Id", "text"], [[i, f"t{k}"] for k, i in enumerate(AWKWARD_IDS)])
    assert P.read_input(path)["Id"].tolist() == AWKWARD_IDS


def test_read_input_trailing_commas_do_not_shift_columns(tmp_path):
    (tmp_path / "in.csv").write_text("Id,text\n007,hello,\n008,world,\n", encoding="utf-8")
    df = P.read_input(tmp_path / "in.csv")
    assert df["Id"].tolist() == ["007", "008"] and df["text"].tolist() == ["hello", "world"]


def test_read_input_rejects_non_utf8(tmp_path):
    (tmp_path / "in.csv").write_bytes("Id,text\n1,caf\xe9\n".encode("latin-1"))
    with pytest.raises(ValueError, match="UTF-8"):
        P.read_input(tmp_path / "in.csv")


# ------------------------------------------------------------------------------------------------ run_file (fake model)


def test_run_file_id_roundtrip_every_awkward_id(tmp_path, keyword_predictor):
    rows = [[i, f"comment fav {k}"] for k, i in enumerate(AWKWARD_IDS)]
    path = write_csv(tmp_path / "input.csv", ["Id", "text"], rows)
    rep = P.run_file(keyword_predictor, path, tmp_path)
    out = read_out(tmp_path / "output_11.csv")
    assert out["Id"].tolist() == AWKWARD_IDS
    assert rep["checks_passed"] and rep["rows"] == len(AWKWARD_IDS)


def test_run_file_keeps_order_after_shuffle(tmp_path, keyword_predictor):
    words = ["fav", "aga", "zzz"]
    rows = [[f"id{k:03d}", f"comment {words[k % 3]} {k}"] for k in range(60)]
    random.Random(7).shuffle(rows)
    path = write_csv(tmp_path / "input.csv", ["Id", "text"], rows)
    P.run_file(keyword_predictor, path, tmp_path)
    out = read_out(tmp_path / "output_11.csv")
    want = {"fav": "Favour", "aga": "Against", "zzz": "None"}
    assert out["Id"].tolist() == [r[0] for r in rows]
    assert out["label"].tolist() == [want[r[1].split()[1]] for r in rows]


def test_run_file_duplicates_kept_and_reported(tmp_path, keyword_predictor, capsys):
    rows = [["1", "fav a"], ["2", "aga b"], ["1", "zzz c"], ["1", "fav d"]]
    path = write_csv(tmp_path / "input.csv", ["Id", "text"], rows)
    rep = P.run_file(keyword_predictor, path, tmp_path)
    assert rep["duplicate_ids"] == {"1": 3}
    assert read_out(tmp_path / "output_11.csv")["label"].tolist() == ["Favour", "Against", "None", "Favour"]
    P.print_report(rep, 0.0, "m")
    assert "WARNING: 1 duplicate Ids" in capsys.readouterr().out


def test_run_file_empty_text_gets_none_without_running_model(tmp_path, keyword_predictor, capsys):
    rows = [["1", "fav"], ["2", ""], ["3", "   "], ["4", "\t"], ["5", "https://x.com @someone"], ["6", "aga"]]
    path = write_csv(tmp_path / "input.csv", ["Id", "text"], rows)
    rep = P.run_file(keyword_predictor, path, tmp_path)
    assert read_out(tmp_path / "output_11.csv")["label"].tolist() == ["Favour", "None", "None", "None", "None",
                                                                       "Against"]
    assert rep["empty_text_rows"] == 3 and rep["empty_after_cleaning_rows"] == 1
    assert keyword_predictor.seen == ["fav", "aga"]
    P.print_report(rep, 0.0, "m")
    out = capsys.readouterr().out
    assert "3 rows with empty or whitespace-only text" in out and "1 rows empty after cleaning" in out


def test_run_file_failed_check_deletes_output(tmp_path, keyword_predictor, monkeypatch):
    path = write_csv(tmp_path / "input.csv", ["Id", "text"], [["1", "fav"], ["2", "aga"]])
    real = P.write_predictions
    monkeypatch.setattr(P, "write_predictions", lambda ids, labels, out: real(ids[:-1], labels[:-1], out))
    with pytest.raises(P.SubmissionError, match="deleted"):
        P.run_file(keyword_predictor, path, tmp_path)
    assert not (tmp_path / "output_11.csv").exists()


def test_run_file_removes_stale_output_when_prediction_fails(tmp_path):
    path = write_csv(tmp_path / "input.csv", ["Id", "text"], [["1", "fav"]])
    (tmp_path / "output_11.csv").write_text("Id,label\nold,None\n", encoding="utf-8")

    class Broken:
        def predict_proba(self, texts):
            raise RuntimeError("model failed")

    with pytest.raises(RuntimeError):
        P.run_file(Broken(), path, tmp_path)
    assert not (tmp_path / "output_11.csv").exists()


def test_run_file_limit_writes_separate_name(tmp_path, keyword_predictor):
    path = write_csv(tmp_path / "input.csv", ["Id", "text"], [[str(k), "fav"] for k in range(10)])
    rep = P.run_file(keyword_predictor, path, tmp_path, limit=3)
    assert rep["output"].endswith("output_11_limit3.csv") and rep["rows"] == 3
    assert not (tmp_path / "output_11.csv").exists()


# ------------------------------------------------------------------------------------------------ CLI (tiny model)


def test_cli_writes_output_11_with_awkward_ids(tmp_path, tiny_encoder_dir):
    rows = [[i, t] for i, t in zip(AWKWARD_IDS, ["जलवायु परिवर्তन গুরুতর", "global warming is fake", "", "   ",
                                                   "garmi bahut hai 🔥🔥", "http://x.co"] * 3)]
    path = write_csv(tmp_path / "input.csv", ["Id", "text", "extra"], [r + ["x"] for r in rows])
    code = P.main(["--input", str(path), "--model", str(tiny_encoder_dir), "--out-dir", str(tmp_path / "o"),
                   "--device", "cpu"])
    assert code == 0
    out_path = tmp_path / "o" / "output_11.csv"
    assert out_path.exists() and sorted(p.name for p in (tmp_path / "o").iterdir()) == ["output_11.csv"]
    out = read_out(out_path)
    assert list(out.columns) == ["Id", "label"]
    assert out["Id"].tolist() == [r[0] for r in rows]
    assert set(out["label"]) <= set(LABELS) and (out["label"] != "").all()


def test_cli_group_id_and_missing_column_exit_code(tmp_path, tiny_encoder_dir, capsys):
    good = write_csv(tmp_path / "in.csv", ["Id", "text"], [["1", "a b c"]])
    assert P.main(["--input", str(good), "--model", str(tiny_encoder_dir), "--out-dir", str(tmp_path),
                   "--group-id", "7", "--device", "cpu"]) == 0
    assert (tmp_path / "output_7.csv").exists()
    bad = write_csv(tmp_path / "bad.csv", ["Id", "comment"], [["1", "a"]])
    assert P.main(["--input", str(bad), "--model", str(tiny_encoder_dir), "--out-dir", str(tmp_path / "b"),
                   "--device", "cpu"]) == 1
    assert "no 'text' column" in capsys.readouterr().err
    assert not (tmp_path / "b" / "output_11.csv").exists()


def test_cli_missing_model_fails_clearly(tmp_path, capsys):
    good = write_csv(tmp_path / "in.csv", ["Id", "text"], [["1", "a"]])
    assert P.main(["--input", str(good), "--model", str(tmp_path / "nope" / "x" / "y"), "--device", "cpu"]) == 1
    assert "could not load the model" in capsys.readouterr().err


def test_cli_single_text(tiny_encoder_dir, capsys):
    assert P.main(["--text", "জলবায়ু পরিবর্তন সত্যি 🌍", "--model", str(tiny_encoder_dir), "--device", "cpu"]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0].split(": ")[1] in LABELS
    assert all(f"P({lab})" in out for lab in LABELS)


def test_thousand_rows_finish(tmp_path, tiny_encoder_dir):
    texts = ["global warming is real", "জলবায়ু পরিবর্তন একটি গুরুতর সমস্যা", "ye sab jhooth hai bhai",
             "बहुत गर्मी है " * 40, ""]
    rows = [[f"{k:04d}", texts[k % len(texts)]] for k in range(1000)]
    path = write_csv(tmp_path / "input.csv", ["Id", "text"], rows)
    t0 = time.time()
    assert P.main(["--input", str(path), "--model", str(tiny_encoder_dir), "--out-dir", str(tmp_path),
                   "--device", "cpu", "--batch-size", "64"]) == 0
    assert time.time() - t0 < 300
    out = read_out(tmp_path / "output_11.csv")
    assert len(out) == 1000 and out["Id"].tolist() == [r[0] for r in rows]
    assert (out["label"][4::5] == "None").all()  # the empty texts


# ------------------------------------------------------------------------------------------------ CSV robustness


def test_unquoted_commas_in_text_are_joined_back(tmp_path):
    (tmp_path / "in.csv").write_text("Id,text\n1,hello, world\n2,a,b,c\n3,x, y,\n4,plain\n", encoding="utf-8")
    df = P.read_input(tmp_path / "in.csv")
    assert df["Id"].tolist() == ["1", "2", "3", "4"]
    assert df["text"].tolist() == ["hello, world", "a,b,c", "x, y", "plain"]
    assert df.attrs["joined_rows"] == 3 and df.attrs["delimiter"] == ","


def test_joined_rows_are_reported(tmp_path, keyword_predictor, capsys):
    (tmp_path / "input.csv").write_text("Id,text\n1,fav, really\n2,aga\n", encoding="utf-8")
    rep = P.run_file(keyword_predictor, tmp_path / "input.csv", tmp_path)
    assert rep["joined_rows"] == 1 and keyword_predictor.seen == ["fav, really", "aga"]
    P.print_report(rep, 0.0, "m")
    assert "WARNING: 1 rows had more fields than the header Id,text" in capsys.readouterr().out


def test_extra_fields_with_another_header_are_an_error(tmp_path):
    (tmp_path / "in.csv").write_text("Id,text,lang\n1,a,hi,oops\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fields"):
        P.read_input(tmp_path / "in.csv")
    (tmp_path / "ok.csv").write_text("Id,text,lang\n1,a,hi,\n2,b\n", encoding="utf-8")
    df = P.read_input(tmp_path / "ok.csv")  # trailing empty cell ignored, short row padded
    assert df["text"].tolist() == ["a", "b"]


@pytest.mark.parametrize("delim", [";", "\t"])
def test_semicolon_and_tab_files(tmp_path, delim):
    body = f"Id{delim}text\n007{delim}hello, world\n1e5{delim}second part\n"
    (tmp_path / "in.csv").write_text(body, encoding="utf-8-sig")
    df = P.read_input(tmp_path / "in.csv")
    assert df.attrs["delimiter"] == delim and df["Id"].tolist() == ["007", "1e5"]
    assert df["text"].tolist() == ["hello, world", "second part"]


def test_semicolons_inside_comments_do_not_fool_the_sniffer(tmp_path):
    (tmp_path / "in.csv").write_text("Id,text\n1,a;b;c;d\n2,e;f;g;h\n3,i;j;k;l\n", encoding="utf-8")
    df = P.read_input(tmp_path / "in.csv")
    assert df.attrs["delimiter"] == "," and df["text"].tolist() == ["a;b;c;d", "e;f;g;h", "i;j;k;l"]


def test_quoted_multiline_text_and_blank_lines(tmp_path):
    (tmp_path / "in.csv").write_text('Id,text\n1,"line one\nline two, with comma"\n\n2,b\n', encoding="utf-8")
    df = P.read_input(tmp_path / "in.csv")
    assert df["Id"].tolist() == ["1", "2"] and df["text"][0] == "line one\nline two, with comma"
    assert df.attrs["joined_rows"] == 0


def test_xlsx_input(tmp_path):
    pytest.importorskip("openpyxl")
    pd.DataFrame({"Id": ["007", "abc", "1e5"], "text": ["hello, world", "", "x"]}).to_excel(
        tmp_path / "in.xlsx", index=False)
    df = P.read_input(tmp_path / "in.xlsx")
    assert df["Id"].tolist() == ["007", "abc", "1e5"] and df["text"].tolist() == ["hello, world", "", "x"]
    assert df.attrs["delimiter"] == "xlsx"


def test_xlsx_without_openpyxl_fails_clearly(tmp_path, monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "openpyxl":
            raise ImportError("no openpyxl")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    (tmp_path / "in.xlsx").write_bytes(b"PK")
    with pytest.raises(ValueError, match="openpyxl"):
        P.read_input(tmp_path / "in.xlsx")


def test_empty_file_fails_clearly(tmp_path):
    (tmp_path / "in.csv").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        P.read_input(tmp_path / "in.csv")
