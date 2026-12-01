"""scripts/push_to_hub.py (dry run only), scripts/make_mock_input.py, scripts/score_predictions.py."""

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


hub = load_script("push_to_hub")
mock = load_script("make_mock_input")
scorer = load_script("score_predictions")


# ------------------------------------------------------------------------------------------------ push_to_hub


def test_push_to_hub_dry_run_lists_files_without_network(tiny_encoder_dir, monkeypatch, capsys):
    import huggingface_hub

    def no_network(*a, **k):
        raise AssertionError("dry run must not touch the Hub")

    monkeypatch.setattr(huggingface_hub, "HfApi", no_network)
    before = sorted(p.name for p in tiny_encoder_dir.iterdir())
    assert hub.main(["--model-dir", str(tiny_encoder_dir), "--repo-id", "someone/terralens-test", "--dry-run"]) == 0
    out = capsys.readouterr().out
    for name in ("model.safetensors", "model_card.json", "README.md", "tokenizer_config.json"):
        assert name in out
    assert "Dry run: nothing uploaded." in out
    assert sorted(p.name for p in tiny_encoder_dir.iterdir()) == before


def test_push_to_hub_limit_implies_dry_run(tiny_encoder_dir, capsys):
    assert hub.main(["--model-dir", str(tiny_encoder_dir), "--repo-id", "a/b", "--limit", "2"]) == 0
    assert "Dry run" in capsys.readouterr().out


def test_push_to_hub_rejects_folder_without_card_or_weights(tmp_path, tiny_encoder_dir):
    with pytest.raises(SystemExit, match="model_card.json"):
        hub.main(["--model-dir", str(tmp_path), "--repo-id", "a/b", "--dry-run"])
    d = tmp_path / "noweights"
    d.mkdir()
    (d / "model_card.json").write_text((tiny_encoder_dir / "model_card.json").read_text(encoding="utf-8"),
                                       encoding="utf-8")
    with pytest.raises(SystemExit, match="no weights"):
        hub.main(["--model-dir", str(d), "--repo-id", "a/b", "--dry-run"])


def test_push_to_hub_repo_id_format():
    with pytest.raises(SystemExit):
        hub.parse_args(["--model-dir", ".", "--repo-id", "noslash"])


# ------------------------------------------------------------------------------------------------ make_mock_input


def fake_source_a(n_hi=30, n_bn=7):
    rows = [{"id": f"h{i}", "text": f"hindi comment {i}", "label": ["Favour", "Against", "None"][i % 3],
             "lang": "hi"} for i in range(n_hi)]
    rows += [{"id": f"b{i}", "text": f"bangla comment {i}", "label": "None", "lang": "bn"} for i in range(n_bn)]
    return pd.DataFrame(rows)


def test_mock_build_shape_ids_empties_and_duplicates():
    a = fake_source_a()
    test_ids = [f"h{i}" for i in range(25)] + [f"b{i}" for i in range(7)]
    inp, gold = mock.build(a, test_ids, {"h0": "RAW hindi 0"}, n_per_lang=20, seed=42)
    assert len(inp) == len(gold) == 40 and list(inp.columns) == ["Id", "text", "notes"]
    assert gold["lang"].value_counts().to_dict() == {"hi": 20, "bn": 20}  # bn sampled with replacement
    assert inp["Id"].tolist() == gold["Id"].tolist()
    assert int(gold["empty_text"].sum()) == 5
    assert (gold.loc[gold["empty_text"] == 1, "label"] == "None").all()
    assert (inp.loc[gold["empty_text"] == 1, "text"].str.strip() == "").all()
    assert inp["Id"].duplicated().sum() == 4
    ids = set(inp["Id"])
    assert any(i.startswith("0") and len(i) > 1 for i in ids) and any(i.startswith(" ") for i in ids)
    assert any("e5" in i for i in ids) and any(len(i) >= 20 for i in ids) and any(i.startswith("abc-") for i in ids)
    assert not set(inp["text"]) & {f"hindi comment {i}" for i in range(25, 30)}  # only test ids used
    inp2, _ = mock.build(a, test_ids, {}, n_per_lang=20, seed=42)
    assert inp2["Id"].tolist() == inp["Id"].tolist()  # fixed seed


def test_mock_input_file_has_bom_and_round_trips(tmp_path):
    from terralens.predict import read_input

    inp, _ = mock.build(fake_source_a(), [f"h{i}" for i in range(30)] + [f"b{i}" for i in range(7)], {}, 20)
    inp.to_csv(tmp_path / "input.csv", index=False, encoding="utf-8-sig")
    assert (tmp_path / "input.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    back = read_input(tmp_path / "input.csv")
    assert back["Id"].tolist() == inp["Id"].tolist() and back["text"].tolist() == inp["text"].tolist()


# ------------------------------------------------------------------------------------------------ score_predictions


def test_score_by_position_with_duplicate_ids():
    gold = pd.DataFrame({"Id": ["1", "1", "2", "3"], "label": ["Favour", "None", "Against", "None"],
                         "lang": ["hi", "bn", "hi", "bn"]})
    pred = pd.DataFrame({"Id": ["1", "1", "2", "3"], "label": ["Favour", "None", "None", "None"]})
    res = scorer.score(pred, gold)
    assert res["accuracy"] == 0.75 and res["n"] == 4
    assert res["per_class"].loc["Favour", "f1"] == 1.0 and res["per_class"].loc["Against", "f1"] == 0.0
    assert set(res["by_group"].index) == {"hi", "bn"}


def test_score_by_unique_id_when_order_differs():
    gold = pd.DataFrame({"Id": ["a", "b"], "label": ["Favour", "Against"]})
    pred = pd.DataFrame({"Id": ["b", "a"], "label": ["Against", "Favour"]})
    assert scorer.score(pred, gold)["macro_f1"] == pytest.approx(2 / 3)  # None has no support


def test_score_refuses_unmatchable_or_bad_labels():
    gold = pd.DataFrame({"Id": ["a", "a"], "label": ["None", "None"]})
    with pytest.raises(SystemExit):
        scorer.score(pd.DataFrame({"Id": ["a", "b"], "label": ["None", "None"]}), gold)
    with pytest.raises(SystemExit, match="outside"):
        scorer.score(pd.DataFrame({"Id": ["a", "a"], "label": ["None", "Favor"]}), gold)


def test_score_cli(tmp_path, capsys):
    pd.DataFrame({"Id": ["1", "2"], "label": ["None", "Favour"]}).to_csv(tmp_path / "p.csv", index=False)
    pd.DataFrame({"Id": ["1", "2"], "label": ["None", "Favour"], "lang": ["hi", "bn"]}).to_csv(
        tmp_path / "g.csv", index=False, encoding="utf-8-sig")
    scorer.main(["--pred", str(tmp_path / "p.csv"), "--gold", str(tmp_path / "g.csv")])
    out = capsys.readouterr().out
    assert "Accuracy:   1.0000" in out and "Macro F1:" in out and "Against F1:" in out
