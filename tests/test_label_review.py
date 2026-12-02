import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from terralens.recipes import apply_label_corrections, load_label_corrections

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sheet_mod = load("make_label_review_sheet")
apply_mod = load("apply_label_review")


def source():
    #            id    lang  gold       mmBERT     Qwen
    spec = [("a1", "bn", "Favour", "None", "None"),       # both agree on another label -> disagree
            ("a2", "hi", "None", "Favour", "Favour"),     # disagree
            ("a3", "hi", "Favour", "None", "Against"),    # models differ from each other -> not selected
            ("a4", "hi", "Against", "Against", "None"),   # Against, not disagree -> group "against"
            ("a5", "bn", "Against", "Against", "Against"),  # against
            ("a6", "hi", "None", "None", "None"),         # correct -> not selected
            ("t1", "hi", "Favour", "None", "None")]       # test id -> never selected
    src = pd.DataFrame([{"id": i, "lang": l, "script": "latin", "text": f"text {i}", "label": g}
                        for i, l, g, _, _ in spec])
    oof = {"cv_mmbert_r5": pd.DataFrame([{"id": i, "fold": "0", "pred": m} for i, _, _, m, _ in spec]),
           "cv_qwen3_8b_5shot": pd.DataFrame([{"id": i, "fold": "0", "pred": q} for i, _, _, _, q in spec])}
    return src, oof


def test_select_groups_order_and_test_exclusion():
    src, oof = source()
    rows = sheet_mod.select(src, {"a1", "a2", "a3", "a4", "a5", "a6"}, oof)
    assert set(rows["id"]) == {"a1", "a2", "a4", "a5"}
    assert list(rows["lang"]) == ["hi", "hi", "bn", "bn"]                   # Hindi first
    assert list(rows["group"]) == ["disagree", "against", "disagree", "against"]
    assert "t1" not in set(rows["id"])


def test_select_cap_cuts_against_group_first():
    src, oof = source()
    rows = sheet_mod.select(src, {"a1", "a2", "a3", "a4", "a5", "a6"}, oof, max_rows=3)
    assert len(rows) == 3
    assert (rows["group"] == "disagree").sum() == 2


def test_sheet_has_no_predictions():
    src, oof = source()
    sheet, key = sheet_mod.build(sheet_mod.select(src, {"a1", "a2", "a4"}, oof))
    assert list(sheet.columns) == ["item", "id", "lang", "text", "current_label", "human_label", "note"]
    assert (sheet["human_label"] == "").all() and list(key["item"]) == list(sheet["item"])


def filled(labels):
    return pd.DataFrame({"item": [f"L{i}" for i in range(len(labels))], "id": ["a1", "a2", "a4", "a5"][:len(labels)],
                         "lang": "hi", "text": "x", "current_label": ["Favour", "None", "Against", "Against"][:len(labels)],
                         "human_label": labels, "note": ""})


def test_corrections_counts_and_normalisation():
    src, _ = source()
    out, counts = apply_mod.corrections(filled(["none", "None", "unsure", ""]), src, {"t1"}, "rev")
    assert out.to_dict("records") == [{"id": "a1", "old": "Favour", "new": "None", "reviewer": "rev"}]
    assert counts["changed"] == 1 and counts["kept"] == 1 and counts["unsure"] == 1 and counts["empty"] == 1
    assert counts["changes"] == {"Favour->None": 1}


def test_corrections_refuse_test_ids_stale_labels_and_bad_values():
    src, _ = source()
    with pytest.raises(ValueError, match="test-split"):
        apply_mod.corrections(filled(["None"]), src, {"a1"}, "rev")
    stale = filled(["None"])
    stale.loc[0, "current_label"] = "Against"
    with pytest.raises(ValueError, match="current_label"):
        apply_mod.corrections(stale, src, set(), "rev")
    with pytest.raises(ValueError, match="unknown"):
        apply_mod.corrections(filled(["maybe"]), src, set(), "rev")


def test_apply_label_corrections_training_rows_and_copies_only(tmp_path):
    path = tmp_path / "corr.csv"
    pd.DataFrame({"id": ["a1", "t1", "a2"], "old": ["Favour", "Favour", "Favour"], "new": ["None", "None", "Against"],
                  "reviewer": "rev"}).to_csv(path, index=False)
    corr = load_label_corrections(path)
    a = pd.DataFrame({"id": ["a1", "t1", "a2", "a6"], "label": ["Favour", "Favour", "None", "None"]})
    extra = pd.DataFrame({"id": ["r1", "r2"], "src_id": ["a1", "a1"], "label": ["Favour", "Favour"],
                          "source_dataset": ["youtube_romanised", "gwsd"]})
    a2, e2, rep = apply_label_corrections(a, extra, corr, protected_ids={"t1"})
    assert list(a2["label"]) == ["None", "Favour", "None", "None"]   # t1 protected; a2 old label does not match
    assert list(e2["label"]) == ["None", "Favour"]                   # only the romanised copy changes
    assert rep == {"corrections_in_file": 2, "source_a_rows_changed": 1, "romanised_copies_changed": 1}
    assert list(a["label"]) == ["Favour", "Favour", "None", "None"]  # input not modified


def test_load_label_corrections_rejects_bad_labels(tmp_path):
    path = tmp_path / "corr.csv"
    pd.DataFrame({"id": ["a1"], "old": ["Favour"], "new": ["Neutral"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="invalid label"):
        load_label_corrections(path)
