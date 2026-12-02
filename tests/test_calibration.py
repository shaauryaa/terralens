import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sheet_mod = load("make_calibration_sheet")
score_mod = load("score_calibration")


def source(n_against_bn=3):
    rows = []
    counts = {("hi", "Against"): 30, ("hi", "Favour"): 40, ("hi", "None"): 60,
              ("bn", "Against"): n_against_bn, ("bn", "Favour"): 40, ("bn", "None"): 60}
    for (lang, lab), n in counts.items():
        for i in range(n):
            rows.append({"id": f"{lang}_{lab}_{i}", "text": f"text {lang} {lab} {i}", "label": lab, "lang": lang,
                         "script": ["latin", "bengali" if lang == "bn" else "devanagari"][i % 2]})
    df = pd.DataFrame(rows)
    split_of = {cid: ["train", "val", "test"][i % 3] for i, cid in enumerate(df["id"])}
    return df, split_of


def test_quotas_oversample_against_and_refill_shortfall():
    assert sheet_mod.quotas(50, {"Against": 99, "Favour": 99, "None": 99}) == {"Favour": 15, "Against": 10,
                                                                               "None": 25}
    q = sheet_mod.quotas(50, {"Against": 3, "Favour": 99, "None": 99})
    assert q["Against"] == 3 and q["None"] == 32 and sum(q.values()) == 50


def test_build_is_blind_balanced_and_deterministic():
    df, split_of = source()
    sheet, key = sheet_mod.build(df, split_of, n_per_lang=50, seed=42)
    assert list(sheet.columns) == ["item", "id", "lang", "text", "human_label"]
    assert (sheet["human_label"] == "").all()
    assert "label" not in key.columns and set(key["split"]) <= {"train", "val", "test"}
    assert list(sheet["item"]) == list(key["item"]) and list(sheet["id"]) == list(key["id"])
    assert sheet["id"].is_unique and len(sheet) == 100
    labels = df.set_index("id").loc[sheet["id"], "label"]
    assert (sheet["lang"] == "hi").sum() == 50
    bn = labels[sheet["lang"].values == "bn"].value_counts()
    assert bn["Against"] == 3                       # all available Against taken
    hi = labels[sheet["lang"].values == "hi"].value_counts()
    assert hi["Against"] == 10 and hi["Favour"] == 15 and hi["None"] == 25
    assert key["script"].nunique() > 1
    sheet2, _ = sheet_mod.build(df, split_of, n_per_lang=50, seed=42)
    assert sheet2.equals(sheet)


def test_build_ignores_comments_outside_splits():
    df, split_of = source()
    split_of = {k: v for k, v in split_of.items() if not k.startswith("hi_Against")}
    sheet, _ = sheet_mod.build(df, split_of, n_per_lang=20, seed=1)
    assert not sheet["id"].str.startswith("hi_Against").any()


def test_normalise_label():
    assert score_mod.normalise_label(" favour ") == "Favour"
    assert score_mod.normalise_label("A") == "Against"
    assert score_mod.normalise_label("NONE") == "None"
    assert score_mod.normalise_label("") is None
    with pytest.raises(ValueError):
        score_mod.normalise_label("maybe")


def write_sheet(path, items, ids, labels, col="human_label"):
    pd.DataFrame({"item": items, "id": ids, "lang": "hi", "text": "t", col: labels}).to_csv(
        path, index=False, encoding="utf-8-sig")


def test_score_two_raters_test_subset_and_blanks(tmp_path):
    items = ["C001", "C002", "C003", "C004", "C005", "C006"]
    ids = ["a", "b", "c", "d", "e", "f"]
    gold = dict(zip(ids, ["Favour", "Against", "None", "None", "Favour", "Against"]))
    write_sheet(tmp_path / "r1.csv", items, ids, ["favour", "A", "n", "None", "F", ""], col="human_label_1")
    write_sheet(tmp_path / "r2.csv", items, ids, ["Favour", "Against", "None", "Favour", "None", "Against"],
                col="human_label_2")
    key = pd.DataFrame({"item": items, "id": ids, "lang": "hi", "script": "latin",
                        "split": ["test", "test", "test", "train", "val", "test"]})
    sheet = score_mod.read_sheets([tmp_path / "r1.csv", tmp_path / "r2.csv"])
    table = score_mod.build_table(sheet, key, gold, {"model": dict(zip(ids, ["Favour"] * 6))})
    body = score_mod.score(table, {"llm_gold": "x", "model": "y"})

    all_r1 = body["subsets"]["all"]["vs_human"]["rater_1"]["llm_gold"]
    assert all_r1["n"] == 5 and all_r1["accuracy"] == 1.0 and all_r1["cohen_kappa"] == 1.0
    test_r2 = body["subsets"]["test_split"]["vs_human"]["rater_2"]["llm_gold"]
    assert test_r2["n"] == 4 and test_r2["accuracy"] == 1.0
    inter = body["subsets"]["all"]["inter_rater"]["rater_1_vs_rater_2"]
    assert inter["n"] == 5 and inter["accuracy"] == 0.6
    model = body["subsets"]["all"]["vs_human"]["rater_1"]["model"]
    assert model["n"] == 5 and model["accuracy"] == 0.4


def test_main_writes_result_without_text(tmp_path):
    items, ids = ["C001", "C002", "C003"], ["a", "b", "c"]
    write_sheet(tmp_path / "s.csv", items, ids, ["Favour", "None", "Against"])
    pd.DataFrame({"item": items, "id": ids, "lang": "hi", "script": "latin", "split": "test"}).to_csv(
        tmp_path / "key.csv", index=False)
    pd.DataFrame({"id": ids, "text": "secret", "label": ["Favour", "None", "None"]}).to_csv(
        tmp_path / "src.csv", index=False)
    rc = score_mod.main(["--sheet", str(tmp_path / "s.csv"), "--key", str(tmp_path / "key.csv"),
                         "--source-a", str(tmp_path / "src.csv"), "--results-dir", str(tmp_path / "res")])
    assert rc == 0
    out = (tmp_path / "res" / "human_calibration.json").read_text(encoding="utf-8")
    assert "secret" not in out and '"cohen_kappa"' in out
