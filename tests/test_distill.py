"""Distillation from teacher probabilities (recipe keys distill_from / distill_alpha) and the teacher-file script."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from terralens import LABELS
from test_recipes import fake_pool, tiny_cfg  # noqa: F401  (fixture re-used)

ROOT = Path(__file__).resolve().parents[1]
COLS = [f"prob_{lab}" for lab in LABELS]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ loss


def test_distill_ce_without_teacher_rows_equals_weighted_ce():
    torch = pytest.importorskip("torch")
    from terralens.models.encoder import distill_ce, weighted_ce

    torch.manual_seed(0)
    logits, y = torch.randn(8, 3), torch.tensor([0, 1, 2, 2, 2, 1, 0, 2])
    cw = torch.tensor([1.5, 4.0, 0.5])
    none = torch.full((8, 3), float("nan"))
    assert torch.allclose(distill_ce(logits, y, cw, none, 0.5), weighted_ce(logits, y, cw))
    sw = torch.tensor([1, 1, 1, 1, 0.3, 0.3, 0.3, 0.3])
    assert torch.allclose(distill_ce(logits, y, cw, none, 0.5, sw), weighted_ce(logits, y, cw, sw))
    # alpha 1: the teacher is ignored even where present
    t = torch.softmax(torch.randn(8, 3), dim=1)
    assert torch.allclose(distill_ce(logits, y, cw, t, 1.0), weighted_ce(logits, y, cw))


def test_distill_ce_mixes_gold_and_teacher_per_row():
    torch = pytest.importorskip("torch")
    from terralens.models.encoder import distill_ce

    torch.manual_seed(1)
    logits, y = torch.randn(4, 3), torch.tensor([0, 1, 2, 1])
    cw = torch.tensor([1.0, 3.0, 0.5])
    t = torch.tensor([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [float("nan")] * 3, [float("nan")] * 3])
    logp = torch.log_softmax(logits, dim=1)
    nll = -logp[torch.arange(4), y]
    soft = -(torch.nan_to_num(t) * logp).sum(1)
    a = torch.tensor([0.5, 0.5, 1.0, 1.0])
    manual = (a * cw[y] * nll + (1 - a) * soft).sum() / (a * cw[y] + (1 - a)).sum()
    assert torch.allclose(distill_ce(logits, y, cw, t, 0.5), manual)
    # alpha 0 with a teacher on every row: mean soft cross-entropy
    full = torch.softmax(torch.randn(4, 3), dim=1)
    assert torch.allclose(distill_ce(logits, y, cw, full, 0.0), (-(full * logp).sum(1)).mean())


# ------------------------------------------------------------------------------------------------ teacher file


def test_load_teacher_renormalises_and_rejects_bad_files(tmp_path):
    from terralens.models.encoder import load_teacher, teacher_matrix

    p = tmp_path / "t.csv"
    pd.DataFrame({"id": ["007", "b"], "prob_Favour": [2, 0], "prob_Against": [0, 1], "prob_None": [2, 0]}).to_csv(p, index=False)
    t = load_teacher(p)
    assert set(t) == {"007", "b"} and np.allclose(t["007"], [0.5, 0, 0.5])  # id kept as a string
    m = teacher_matrix(["b", "zzz", "007"], t)
    assert np.allclose(m[0], [0.1 / 3, 0.9 + 0.1 / 3, 0.1 / 3]) and np.isnan(m[1]).all()
    assert np.allclose(m[[0, 2]].sum(axis=1), 1.0)
    pd.DataFrame({"id": ["a", "a"], "prob_Favour": [1, 1], "prob_Against": [0, 0], "prob_None": [0, 0]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="duplicated"):
        load_teacher(p)
    pd.DataFrame({"id": ["a"], "prob_Favour": [1]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_teacher(p)
    pd.DataFrame({"id": ["a"], "prob_Favour": [0], "prob_Against": [0], "prob_None": [0]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="valid"):
        load_teacher(p)


def test_make_teacher_probs_checks_pool_coverage(tmp_path):
    mod = _script("make_teacher_probs")
    files = []
    for k, ids in enumerate([["a", "b"], ["c"]]):
        f = tmp_path / f"x_fold{k}.csv"
        pd.DataFrame({"id": ids, "gold": "None", "prob_Favour": 0.2, "prob_Against": 0.2,
                      "prob_None": 0.6}).to_csv(f, index=False)
        files.append(f)
    out = mod.build_teacher(files, {"a", "b", "c"})
    assert list(out.columns) == ["id", *COLS] and len(out) == 3 and "gold" not in out.columns
    with pytest.raises(SystemExit, match="1 missing"):
        mod.build_teacher(files, {"a", "b", "c", "d"})
    with pytest.raises(SystemExit, match="duplicated"):
        mod.build_teacher(files + [files[0]], None)


def test_teacher_from_predictions_one_hot_and_checks(tmp_path):
    mod = _script("make_teacher_probs")
    f = tmp_path / "x_test.csv"
    pd.DataFrame({"id": ["t1", "t2", "t3"], "gold": ["None", "None", "Favour"],
                  "pred": ["Favour", "Against", "None"]}).to_csv(f, index=False)
    out = mod.teacher_from_predictions(f, {"t1", "t2", "t3"}, {"a", "b"})
    assert list(out.columns) == ["id", *COLS] and "gold" not in out.columns
    assert out[COLS].to_numpy().tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    with pytest.raises(SystemExit, match="1 missing"):
        mod.teacher_from_predictions(f, {"t1", "t2", "t3", "t4"}, set())
    with pytest.raises(SystemExit, match="CV pool"):
        mod.teacher_from_predictions(f, {"t1", "t2", "t3"}, {"t2"})
    pd.DataFrame({"id": ["t1"], "pred": ["maybe"]}).to_csv(f, index=False)
    with pytest.raises(SystemExit, match="unknown predicted labels"):
        mod.teacher_from_predictions(f, {"t1"}, set())


# ------------------------------------------------------------------------------------------------ training path


def test_train_fold_with_distillation_records_teacher_rows(fake_pool, tmp_path):  # noqa: F811
    from conftest import TINY_ENCODER, local_snapshot

    from terralens.models.encoder import train_fold

    pool, p = fake_pool
    teacher = pool[["id"]].copy()
    teacher[COLS] = [[1.0, 0.0, 0.0]] * len(pool)
    tp = tmp_path / "teacher.csv"
    teacher.to_csv(tp, index=False)
    cfg = tiny_cfg(local_snapshot(TINY_ENCODER), [p["romanised"]])
    cfg.update({"distill_from": str(tp), "distill_alpha": 0.5})
    out = train_fold(cfg, 3, "unused.csv", results_dir=tmp_path / "res")
    d = out["distill"]
    n_a = int((pool["fold"] != 3).sum())  # every Source A training row has a teacher row; extra rows do not
    assert d["train_rows_with_teacher"] == n_a and d["train_rows_without_teacher"] == 3
    assert d["alpha"] == 0.5 and out["recipe"]["distill_alpha"] == 0.5
    js = json.loads((tmp_path / "res" / "cv" / "cv_tiny_r9_fold3.json").read_text())
    assert js["distill"]["train_rows_with_teacher"] == n_a


def test_plan_has_cv_distill_job_with_bundled_teacher():
    cv_plan = _script("cv_plan")
    if not cv_plan.DISTILL_TEACHER.exists():
        pytest.skip("teacher file not built")
    j = cv_plan.find_job("cv-distill")
    assert j["available"] and j["folds"] == [0, 1, 2, 3, 4]
    assert j["include"] == ["data/teacher/cv_qwen3_8b_5shot_oof.csv"]
    assert "configs/cv_mmbert_r5_distill.yaml" in j["cmds"][0]
