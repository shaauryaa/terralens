"""CV aggregation, ensembles, Kaggle job building / fetching and the launch plan (no network, no GPU)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from terralens import LABELS
from terralens import cv_summary as S
from terralens.cv import one_hot, write_oof

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def fake_run(cv_dir, pred_dir, exp_id, acc, seed=0, cost=0, n=150):
    """Write 5 OOF files + fold JSONs for a fake run that is right with probability ``acc``."""
    rng = np.random.default_rng(seed)
    ids = [f"c{i}" for i in range(n)]
    gold = [LABELS[i % 3] for i in range(n)]
    for k in range(5):
        idx = [i for i in range(n) if i % 5 == k]
        pred = [gold[i] if rng.random() < acc else LABELS[(LABELS.index(gold[i]) + 1) % 3] for i in idx]
        df = pd.DataFrame({"id": [ids[i] for i in idx], "video_id": [f"v{i // 6}" for i in idx],
                           "label": [gold[i] for i in idx], "lang": ["hi" if i % 2 else "bn" for i in idx],
                           "script": "latin"})
        write_oof(pred_dir / f"{exp_id}_fold{k}.csv", df, k, pred, one_hot(pred))
        S.write_json(cv_dir / f"{exp_id}_fold{k}.json", {
            "kind": "cv_fold", "fold": k, "n_folds": 5, "cost": cost, "model_kind": "encoder",
            "config": {"model_name": "m"}, "best_epoch": 2.0 + (k % 2),
            "best": {"loss_gap": 0.1 * k}, "history": [], "data": {"train": 100}})


@pytest.fixture
def cv_dirs(tmp_path):
    cv_dir, pred_dir = tmp_path / "cv", tmp_path / "pred"
    cv_dir.mkdir()
    pred_dir.mkdir()
    fake_run(cv_dir, pred_dir, "cheap", 0.70, seed=1, cost=0)
    fake_run(cv_dir, pred_dir, "pricey", 0.95, seed=2, cost=10)
    fake_run(cv_dir, pred_dir, "pricey_same", 0.70, seed=1, cost=10)
    return cv_dir, pred_dir


def test_fold_files_match_exact_exp_id(cv_dirs):
    cv_dir, pred_dir = cv_dirs
    assert len(S.fold_files("pricey", pred_dir, "csv")) == 5  # not pricey_same
    with pytest.raises(FileNotFoundError):
        S.load_oof("nope", pred_dir)


def test_summary_fields(cv_dirs):
    cv_dir, pred_dir = cv_dirs
    s = S.summarise("cheap", S.load_oof("cheap", pred_dir), S.load_fold_jsons("cheap", cv_dir), n_boot=100)
    assert s["n"] == 150 and s["folds_present"] == [0, 1, 2, 3, 4] and s["n_videos"] == 25
    assert s["median_best_epoch"] == 2.0 and s["loss_gap_at_best_mean"] == pytest.approx(0.2)
    assert s["selection_score"] == pytest.approx((s["pooled"]["macro_f1"] + s["balanced_prior"]["mean"]) / 2, abs=1e-4)
    assert s["pooled"]["ci95_video"]["unit"] == "video" and set(s["pooled"]["by_lang"]) == {"hi", "bn"}
    assert len(s["per_fold"]) == 5 and s["fold_macro_f1_sd"] >= 0


def test_selection_prefers_cheap_unless_clearly_beaten(cv_dirs):
    cv_dir, pred_dir = cv_dirs
    ids = ["cheap", "pricey", "pricey_same"]
    oofs = {e: S.load_oof(e, pred_dir) for e in ids}
    sums = {e: S.summarise(e, oofs[e], S.load_fold_jsons(e, cv_dir), n_boot=100) for e in ids}
    sel = S.run_selection(sums, oofs, "t", n_boot=200)
    assert sel["visit_order"][0] == "cheap" and sel["chosen"] == "pricey"
    same = S.run_selection({e: sums[e] for e in ("cheap", "pricey_same")},
                           {e: oofs[e] for e in ("cheap", "pricey_same")}, "t2", n_boot=200)
    assert same["chosen"] == "cheap"  # identical predictions: gain 0, keep the cheaper run
    report = S.render_report(list(sums.values()), [sel])
    assert "| pricey |" in report and "**Chosen: pricey**" in report and "Selection rule" in report


def test_compare_on_common_comments_only(cv_dirs):
    cv_dir, pred_dir = cv_dirs
    a = S.load_oof("pricey", pred_dir)
    b = S.load_oof("cheap", pred_dir)
    partial = a[a["fold"] < 3]
    out = S.compare_oof(partial, b, 0.99, 0.1, n_boot=100)
    assert out["n_common"] == len(partial) and not out["same_comments"]
    assert out["score_diff"] < 0.89  # recomputed on the common comments, not the given scores
    assert out["fold_wins"]["folds"] == 3


def test_ensemble_mean_and_nested(cv_dirs, monkeypatch):
    cv_dir, pred_dir = cv_dirs
    ens = _load("ensemble_cv")
    base, probs, dropped = ens.aligned(["cheap", "pricey"], pred_dir)
    assert len(base) == 150 and dropped == {"cheap": 0, "pricey": 0}
    from terralens.cv import average_probs, nested_cv_weights

    mean = average_probs(probs)
    assert np.allclose(mean.sum(axis=1), 1)
    nested, by_fold = nested_cv_weights(base["gold"].to_numpy(dtype=object), probs, base["fold"].to_numpy())
    assert set(by_fold) == {"0", "1", "2", "3", "4"} and all(w[1] > w[0] for w in by_fold.values())
    ens.write_variant("e_nested", base, nested, ["cheap", "pricey"],
                      [S.load_fold_jsons(m, cv_dir) for m in ("cheap", "pricey")], by_fold, cv_dir, pred_dir, None,
                      {"combination": "test"})
    js = json.loads((cv_dir / "e_nested_fold0.json").read_text())
    assert js["model_kind"] == "ensemble" and js["cost"] == 10 and js["members"] == ["cheap", "pricey"]
    assert len(S.load_oof("e_nested", pred_dir)) == 150


def test_aggregate_script_dry_run_end_to_end(tmp_path, monkeypatch):
    agg = _load("aggregate_cv")
    cv_dir, pred_dir = tmp_path / "cv", tmp_path / "pred"
    fake_run(cv_dir, pred_dir, "r0", 0.6, seed=3)
    fake_run(cv_dir, pred_dir, "r1", 0.9, seed=4, cost=1)
    monkeypatch.setattr(agg, "dirs", lambda dry=False: (cv_dir, pred_dir))
    report = tmp_path / "cv_results.md"
    sums = agg.aggregate(["r0", "r1"], dry_run=True, n_boot=100, select=True, group="g", report=report)
    assert set(sums) == {"r0", "r1"} and (cv_dir / "selection_g.json").exists()
    assert (cv_dir / "r0_summary.json").exists() and "r1" in report.read_text(encoding="utf-8")
    assert agg.all_exp_ids(cv_dir) == ["r0", "r1"]


# ------------------------------------------------------------------------------------------------ Kaggle jobs


@pytest.fixture
def kj(monkeypatch, tmp_path):
    mod = _load("kaggle_jobs")
    monkeypatch.setattr(mod, "BUILD", tmp_path / "build")
    return mod


def test_expand_commands(kj, tmp_path):
    out = kj.expand_commands(["a --fold {fold}", "b"], [0, 2])
    assert out == ["a --fold 0", "a --fold 2", "b"]
    f = tmp_path / "cmds.txt"
    f.write_text("# comment\nc --fold {fold}\n\nd\n", encoding="utf-8")
    assert kj.expand_commands([], [1], str(f)) == ["c --fold 1", "d"]
    with pytest.raises(SystemExit):
        kj.expand_commands(["a --fold {fold}"], None)


def test_build_kernel_embeds_budget_and_cv_folds(kj):
    folder = kj.build_kernel("t", ["echo 1"], "user", ["emoji"], ["terralens-data"], budget=123)
    src = (folder / "run.py").read_text(encoding="utf-8")
    compile(src, "run.py", "exec")
    assert "BUDGET_MIN = 123" in src and "start_new_session=True" in src and "outputs/models" in src
    import base64
    import io
    import re
    import tarfile

    code = base64.b64decode(re.search(r'CODE_B64 = "([^"]+)"', src).group(1))
    names = tarfile.open(fileobj=io.BytesIO(code)).getnames()
    assert "data/splits/cv_folds.csv" in names and not any(n.startswith("data/processed") for n in names)
    assert not any(n.endswith(".env") for n in names)


def test_model_rel(kj):
    assert kj.model_rel(("terralens", "outputs", "models", "m1", "model.safetensors")) == \
        Path("outputs/models/m1/model.safetensors")
    assert kj.model_rel(("terralens", "results", "x.json")) is None
    assert kj.model_rel(("outputs", "models", "file.txt")) is None


def test_fetch_copies_results_and_model_folders(kj, monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    monkeypatch.setattr(kj, "ROOT", repo)

    def fake_kaggle(args, env, check=True):
        dest = Path(args[args.index("-p") + 1])
        for rel in ("terralens/results/cv/x_fold0.json", "terralens/results/predictions/cv/x_fold0.csv",
                    "terralens/outputs/models/x/model.safetensors", "terralens/outputs/models/x/model_card.json",
                    "terralens/results/x_dryrun8.json"):
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            (dest / rel).write_text("{}", encoding="utf-8")

        class R:
            stdout, stderr, returncode = "", "", 0

        return R()

    monkeypatch.setattr(kj, "kaggle", fake_kaggle)
    args = type("A", (), {"name": "job", "models": True})()
    kj.cmd_fetch(args, {"KAGGLE_USERNAME": "u"})
    assert (repo / "results/cv/x_fold0.json").exists() and (repo / "results/predictions/cv/x_fold0.csv").exists()
    assert (repo / "outputs/models/x/model.safetensors").exists()
    assert (repo / "outputs/models/x/model_card.json").exists()
    assert not (repo / "results/x_dryrun8.json").exists()
    args.models = False
    import shutil

    shutil.rmtree(repo / "outputs")
    kj.cmd_fetch(args, {"KAGGLE_USERNAME": "u"})
    assert not (repo / "outputs/models").exists()


def test_launch_plan_order_budget_and_commands():
    plan = _load("cv_plan")
    pl = plan.plan(None)
    names = [j["name"] for j in pl["jobs"]]
    assert names[:6] == ["stage0-safety", "cv-a", "cv-c", "cv-b-r0", "cv-b-best", "final"]
    scoped = [f"final-mmbert-{pl['best_recipe']}"] if pl["best_recipe"] else []
    assert names[6:] == scoped + ["cv-distill"]
    s0 = pl["jobs"][0]
    assert s0["available"] and "--safety-net" in s0["cmds"][0] and "--mode all" in s0["cmds"][0]
    assert "--epochs 3 " in s0["cmds"][0]  # best epoch of results/e2_mmbert.json
    for j in pl["jobs"]:
        assert j["push"] == f"python scripts/kaggle_jobs.py push-plan --job {j['name']}"
        assert "<" not in j["push"] and j["estimated_gpu_minutes"] >= 0
        if j["push_expanded"] and "--pip" in j["push_expanded"]:
            assert '"transformers>=4.56"' in j["push_expanded"]  # quoted: >= would be a shell redirect
    if not (ROOT / "results/cv/selection_stage_a.json").exists():
        assert not pl["jobs"][4]["available"] and "selection_stage_a" in pl["jobs"][4]["needs"]
    # Stage B rule: every recipe at most 240 GPU minutes; 3 folds first, then a cap on extra rows
    for rc, v in pl["stage_b_by_recipe"].items():
        assert v["minutes"] <= plan.STAGE_B_LIMIT
    r3 = pl["stage_b_by_recipe"]["r3"]
    assert r3["folds"] == [0, 1, 2] and r3["extra_max_rows"] is not None and len(r3["steps"]) == 2
    assert pl["stage_b_by_recipe"]["r0"]["extra_max_rows"] is None


def test_launch_plan_marks_final_unavailable_when_an_ensemble_is_selected(monkeypatch):
    plan = _load("cv_plan")
    real = plan._load
    monkeypatch.setattr(plan, "_load", lambda p: {"chosen": "ens3_nested"} if p.name == "selection_final.json"
                        else real(p))
    fin = next(j for j in plan.plan(None)["jobs"] if j["name"] == "final")
    assert not fin["available"] and fin["push_expanded"] is None and fin["cmds"] == []
    assert "ens3_nested" in fin["note"]


def test_launch_plan_with_a_known_recipe_caps_the_command():
    plan = _load("cv_plan")
    j = next(x for x in plan.plan("r3")["jobs"] if x["name"] == "cv-b-best")
    assert j["available"] and j["folds"] == [0, 1, 2]
    assert f"--extra-max-rows {j['extra_max_rows']}" in j["cmds"][0]
    assert "--recipe-from configs/cv_mmbert_r3.yaml" in j["cmds"][0]


def test_scoped_mmbert_final_job_has_test_check_then_three_seeds():
    plan = _load("cv_plan")
    pl = plan.plan("r5") if (ROOT / "results/cv/cv_mmbert_r5_summary.json").exists() else None
    if pl is None:
        pytest.skip("no cv_mmbert_r5 summary")
    j = next(x for x in pl["jobs"] if x["name"] == "final-mmbert-r5")
    assert j["available"] and j["include"] == ["results/cv/cv_mmbert_r5_summary.json"]
    assert "--seed 42 --mode test-check" in j["cmds"][0]
    assert [c.split("--seed ")[1].split()[0] for c in j["cmds"][1:]] == ["42", "43", "44"]
    assert all("--mode all --save-model-dir outputs/models" in c for c in j["cmds"][1:])


def test_final_fit_names_model_folders_per_seed(monkeypatch):
    ff = _load("final_fit")
    seen = []
    monkeypatch.setattr(ff, "train_final", lambda cfg, *a, **k: seen.append(cfg["exp_suffix"]))
    for seed in (42, 43):
        ff.main(["--config", "configs/cv_mmbert_r5.yaml", "--mode", "all", "--epochs", "1", "--seed", str(seed)])
    ff.main(["--config", "configs/cv_mmbert_r5.yaml", "--mode", "test-check", "--epochs", "1", "--seed", "43"])
    assert seen == ["", "_s43", ""]


def test_final_spec_maps_selected_runs_to_final_fit_flags():
    plan = _load("cv_plan")
    fs = plan.final_spec("cv_qlora_r3", {"median_best_epoch": 1.5, "recipe": {"extra_max_rows": 2850}})
    assert fs["flags"] == ("--config configs/cv_qlora.yaml --recipe-from configs/cv_mmbert_r3.yaml "
                           "--extra-max-rows 2850") and fs["epochs"] == 1.5
    assert plan.final_spec("cv_mmbert_r1", {"median_best_epoch": 3})["flags"] == "--config configs/cv_mmbert_r1.yaml"
    assert plan.final_spec("cv_qlora_r0", {"median_best_epoch": 2})["flags"] == "--config configs/cv_qlora.yaml"
    with pytest.raises(SystemExit, match="ensembles"):
        plan.final_spec("ens3_nested", {"median_best_epoch": None})


def test_push_plan_builds_job_args_and_refuses_unavailable_jobs(kj):
    args = kj.plan_job_args("stage0-safety", limit=1)
    assert args.name == "stage0-safety" and args.limit == 1 and "--safety-net" in args.cmd[0]
    args = kj.plan_job_args("cv-a")
    assert args.folds == [0, 1, 2, 3, 4] and len(kj.expand_commands(args.cmd, args.folds)) == 30
    if not (ROOT / "results/cv/selection_stage_a.json").exists():
        with pytest.raises(SystemExit, match="cannot be pushed yet"):
            kj.plan_job_args("cv-b-best")
