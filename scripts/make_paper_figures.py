"""Data figures for the TerraLens paper (paper/figures/*.pdf), drawn from results/*.json and results/cv/*.json only.

Every number shown is read from a results file at run time; the only arithmetic is row-normalising a stored
confusion matrix. Values are printed with ``f"{x:.3f}"``, the same formatting used for the paper's tables.

Figures (vector PDF, drawn at printed size: single column 3.5 in wide; serif font at 7-8 pt; no in-plot titles)
    fig_recipes.pdf     mmBERT-base recipes R0-R5: pooled OOF Macro F1 with 95% video CI, balanced-prior Macro F1,
                        R0 control as reference lines (results/cv/cv_mmbert_r{0..5}_summary.json,
                        chosen recipe from results/cv/selection_stage_a.json)
    fig_models.pdf      final CV comparison, dot and whisker per system (results/cv/*_summary.json,
                        chosen system from results/cv/selection_final.json)
    fig_confusion.pdf   test confusion matrices, hosted mmBERT R5 alone and with the LLM vote
                        (results/hybrid_test_check.json; orientation checked against stored precision/recall and
                        against results/final_test_check.json)
    fig_robustness.pdf  clean test, noisy test, challenge set and its phenomena
                        (results/robustness_e4_qlora.json, results/robustness_e3_best_plus_bcd.json,
                        results/final_test_check.json)
    fig_data.pdf        Source A class distribution per language (results/dataset_stats.json)

Usage:
    python scripts/make_paper_figures.py
    python scripts/make_paper_figures.py --limit 1     # dry run: print the numbers each figure shows, draw nothing
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CV_DIR = RESULTS / "cv"
OUT_DIR = ROOT / "paper" / "figures"
SEED = 42  # nothing is sampled here; kept for the script convention

COL_W = 3.5  # IEEE single column, inches
LABELS = ("Favour", "Against", "None")
LANG_NAME = {"hi": "Hindi", "bn": "Bengali"}
# Class colours: Favour teal and Against orange as in scripts/make_report_figures.py, None grey.
CLASS_COLORS = {"Favour": "#0fa07a", "Against": "#f0612a", "None": "#9a9a9a"}
CLASS_HATCH = {"Favour": "", "Against": "xxxx", "None": "...."}
# Okabe-Ito colour-blind-safe palette for non-class series.
BLUE, VERMILLION, SKY, PURPLE, YELLOW = "#0072B2", "#D55E00", "#56B4E9", "#CC79A7", "#E69F00"
INK, GRID, HILITE = "#000000", "#d9d9d9", "#ececec"

RECIPES = ("r0", "r1", "r2", "r3", "r4", "r5")
SYSTEMS = (  # final CV comparison: exp_id, row label
    ("cv_qwen3_8b_0shot", "Qwen3-8B, 0-shot"),
    ("cv_qwen3_8b_5shot", "Qwen3-8B, 5-shot"),
    ("cv_mmbert_r5", "mmBERT R5 (hosted)"),
    ("cv_mmbert_r5_distill", "mmBERT R5 + distillation"),
    ("cv_qlora_r5", "QLoRA Qwen3-4B R5"),
    ("ens_mmbert_qlora_nested", "mmBERT + QLoRA"),
    ("ens3_nested", "mmBERT + QLoRA + Qwen3-8B"),
)
PHENOMENON_ORDER = ("implicit", "negation", "sarcasm", "topic_not_target")
PHENOMENON_NAME = {"implicit": "Implicit", "negation": "Negation", "sarcasm": "Sarcasm",
                   "topic_not_target": "Topic,\nnot target"}

_fonts = {f.name for f in font_manager.fontManager.ttflist}
SERIF = next((f for f in ("Times New Roman", "STIXGeneral", "DejaVu Serif") if f in _fonts), "serif")
STYLE = {
    "font.family": "serif", "font.serif": [SERIF], "mathtext.fontset": "stix", "font.size": 7.5,
    "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "hatch.linewidth": 0.5, "legend.frameon": False, "legend.handlelength": 1.4, "legend.columnspacing": 1.0,
}

READ: list[Path] = []  # every results file read in this run (checked by the tests)


def load(path: Path) -> dict:
    READ.append(path)
    return json.loads(path.read_text(encoding="utf-8"))


def f3(x: float) -> str:
    return f"{x:.3f}"


def input_files(results_dir: Path = RESULTS) -> list[Path]:
    """Every results file the figures read."""
    cv = results_dir / "cv"
    files = [cv / f"cv_mmbert_{r}_summary.json" for r in RECIPES] + [cv / "selection_stage_a.json"]
    files += [cv / f"{e}_summary.json" for e, _ in SYSTEMS if e != "cv_mmbert_r5"] + [cv / "selection_final.json"]
    files += [results_dir / n for n in ("hybrid_test_check.json", "final_test_check.json",
                                        "robustness_e4_qlora.json", "robustness_e3_best_plus_bcd.json",
                                        "dataset_stats.json")]
    return files


# ---------------------------------------------------------------- numbers (pure functions, tested)
def recipe_data(cv_dir: Path = CV_DIR) -> dict:
    rows = []
    for r in RECIPES:
        s = load(cv_dir / f"cv_mmbert_{r}_summary.json")
        rows.append({"exp_id": f"cv_mmbert_{r}", "recipe": r.upper(), "macro_f1": s["pooled"]["macro_f1"],
                     "ci": tuple(s["pooled"]["ci95_video"]["macro_f1"]), "balanced": s["balanced_prior"]["mean"],
                     "n": s["n"], "folds": s["folds_present"]})
    chosen = load(cv_dir / "selection_stage_a.json")["chosen"]
    assert chosen in {d["exp_id"] for d in rows}, chosen
    return {"rows": rows, "chosen": chosen, "control": rows[0]}


def model_data(cv_dir: Path = CV_DIR) -> dict:
    sel = load(cv_dir / "selection_final.json")
    rows = []
    for exp_id, label in SYSTEMS:
        s = load(cv_dir / f"{exp_id}_summary.json")
        if exp_id.startswith("ens"):
            assert exp_id in sel["visit_order"], f"{exp_id} is not in selection_final.json"
        rows.append({"exp_id": exp_id, "label": label, "macro_f1": s["pooled"]["macro_f1"],
                     "ci": tuple(s["pooled"]["ci95_video"]["macro_f1"]), "n": s["n"],
                     "folds": list(s["folds_present"]), "all_folds": len(s["folds_present"]) == s["n_folds"]})
    assert sel["chosen"] in {d["exp_id"] for d in rows}, sel["chosen"]
    rows.sort(key=lambda d: d["macro_f1"])  # bottom to top by score
    return {"rows": rows, "chosen": sel["chosen"]}


def confusion_orientation(block: dict) -> str:
    """'outer_is_predicted' or 'outer_is_gold' for a {outer: {inner: count}} matrix, decided by which reading
    reproduces the stored per-class precision, recall and support. Raises if neither does."""
    cm, pc = block["confusion_matrix"], block["per_class"]

    def matches(pred_outer: bool) -> bool:
        for c in LABELS:
            col = sum(cm[o][c] for o in LABELS)  # inner key c summed over outer keys
            row = sum(cm[c].values())
            pred_n, gold_n = (row, col) if pred_outer else (col, row)
            if gold_n != pc["support"][c]:
                return False
            if abs(cm[c][c] / pred_n - pc["precision"][c]) > 1e-6 or abs(cm[c][c] / gold_n - pc["recall"][c]) > 1e-6:
                return False
        return True

    if matches(True) and not matches(False):
        return "outer_is_predicted"
    if matches(False) and not matches(True):
        return "outer_is_gold"
    raise ValueError("confusion matrix orientation does not match the stored precision/recall")


def gold_by_pred(block: dict) -> list[list[int]]:
    """Rows = gold label, columns = predicted label (order LABELS)."""
    cm = block["confusion_matrix"]
    if confusion_orientation(block) == "outer_is_predicted":
        return [[cm[p][g] for p in LABELS] for g in LABELS]
    return [[cm[g][p] for p in LABELS] for g in LABELS]


def confusion_data(results_dir: Path = RESULTS) -> dict:
    hy = load(results_dir / "hybrid_test_check.json")
    local, hybrid = hy["local_only"], hy["variants"]["gemini"]["hybrid"]
    orient = {"local_only": confusion_orientation(local), "gemini_hybrid": confusion_orientation(hybrid)}
    assert orient == {"local_only": "outer_is_predicted", "gemini_hybrid": "outer_is_predicted"}, orient
    panels = [("mmBERT R5", gold_by_pred(local), local["macro_f1"]),
              ("+ LLM vote", gold_by_pred(hybrid), hybrid["macro_f1"])]
    # cross-check: the local-only matrix equals the gold x pred matrix stored by the test check itself
    ftc = load(results_dir / "final_test_check.json")["test"]["confusion_matrix"]
    assert tuple(ftc["rows_gold_cols_pred"]) == LABELS and ftc["matrix"] == panels[0][1]
    shares = [[[v / sum(row) for v in row] for row in m] for _, m, _ in panels]
    return {"panels": panels, "row_share": shares, "orientation": orient}


def _phen_mean(rob_plain: dict) -> dict:
    return {k: (v["mean"], v["std"] if v["n_runs"] > 1 else None)
            for k, v in rob_plain["mean_std"]["challenge_by_phenomenon"].items()}


def robustness_data(results_dir: Path = RESULTS) -> dict:
    groups = []
    for name, fname in (("QLoRA Qwen3-4B", "robustness_e4_qlora.json"),
                        ("mmBERT + B+C+D", "robustness_e3_best_plus_bcd.json")):
        plain = load(results_dir / fname)["plain"]
        ms = plain["mean_std"]
        n_runs = ms["test_macro_f1"]["n_runs"]
        sd = (lambda k: ms[k]["std"] if n_runs > 1 else None)
        vals = {"clean": (ms["test_macro_f1"]["mean"], sd("test_macro_f1")),
                "noisy": (ms["noisy_macro_f1"]["mean"], sd("noisy_macro_f1")),
                "challenge": (ms["challenge_macro_f1"]["mean"], sd("challenge_macro_f1"))}
        vals.update(_phen_mean(plain))
        label = f"{name} ({n_runs} seeds)" if n_runs > 1 else name
        groups.append({"name": label, "values": vals, "n_runs": n_runs})
    ftc = load(results_dir / "final_test_check.json")
    ex = ftc.get("extra_eval") or {}
    if "test_noisy" in ex and "challenge" in ex:
        vals = {"clean": (ftc["test"]["macro_f1"], None), "noisy": (ex["test_noisy"]["macro_f1"], None),
                "challenge": (ex["challenge"]["macro_f1"], None)}
        for k, v in (ex["challenge"].get("by_phenomenon") or {}).items():
            vals[k] = (v["macro_f1"], None)
        groups.append({"name": "mmBERT R5 (hosted)", "values": vals, "n_runs": 1})
    phen = [p for p in PHENOMENON_ORDER if any(p in g["values"] for g in groups)]
    phen += sorted({k for g in groups for k in g["values"]} - set(phen) - {"clean", "noisy", "challenge"})
    return {"groups": groups, "categories": ["clean", "noisy", "challenge", *phen]}


def data_dist(results_dir: Path = RESULTS) -> dict:
    ds = load(results_dir / "dataset_stats.json")
    return {LANG_NAME[k]: {c: ds["class_by_lang"][k][c] for c in LABELS} for k in ("hi", "bn")}


# ---------------------------------------------------------------- figures
def _save(fig, name: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, format="pdf", metadata={"CreationDate": None, "Creator": None})
    plt.close(fig)
    return path


def _value_grid(ax, axis: str = "y") -> None:
    getattr(ax, f"{axis}axis").grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def fig_recipes(d: dict, out_dir: Path) -> Path:
    rows, ctrl = d["rows"], d["control"]
    fig, ax = plt.subplots(figsize=(COL_W, 1.55), layout="constrained")
    xs = list(range(len(rows)))
    dx = 0.17
    ci_i = next(i for i, r in enumerate(rows) if r["exp_id"] == d["chosen"])
    ax.axvspan(ci_i - 0.45, ci_i + 0.45, color=HILITE, zorder=0, linewidth=0)
    ax.axhline(ctrl["balanced"], color=VERMILLION, linestyle=(0, (4, 2)), linewidth=0.8, zorder=1)
    ax.axhline(ctrl["macro_f1"], color=BLUE, linestyle=(0, (1, 1.5)), linewidth=0.8, zorder=1)
    for x, r in zip(xs, rows):
        chosen = r["exp_id"] == d["chosen"]
        ew = 1.3 if chosen else 0.6
        lo, hi = r["ci"]
        ax.errorbar(x - dx, r["macro_f1"], yerr=[[r["macro_f1"] - lo], [hi - r["macro_f1"]]], fmt="o", ms=4.2,
                    color=BLUE, mec=INK if chosen else BLUE, mew=ew, elinewidth=0.9, capsize=2, zorder=3)
        ax.plot(x + dx, r["balanced"], "D", ms=4.2, color="white", mec=VERMILLION if not chosen else INK,
                mew=1.3 if chosen else 1.0, zorder=3)
        ax.plot(x + dx, r["balanced"], "D", ms=2.0, color=VERMILLION, zorder=4)
        wt = "bold" if chosen else "normal"
        ax.annotate(f3(r["macro_f1"]), (x - dx, hi), xytext=(0, 1.5), textcoords="offset points", ha="center",
                    va="bottom", fontsize=6, fontweight=wt)
        ax.annotate(f3(r["balanced"]), (x + dx, r["balanced"]), xytext=(0, -4), textcoords="offset points",
                    ha="center", va="top", fontsize=6, fontweight=wt)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["recipe"] + ("\n(chosen)" if r["exp_id"] == d["chosen"] else "") for r in rows])
    ax.get_xticklabels()[ci_i].set_fontweight("bold")
    ax.tick_params(axis="x", length=0)
    lo = min(min(r["ci"][0] for r in rows), min(r["balanced"] for r in rows))
    hi = max(r["ci"][1] for r in rows)
    ax.set_ylim(lo - 0.035, hi + 0.03)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylabel("Macro F1 (out-of-fold)")
    _value_grid(ax)
    handles = [Line2D([], [], marker="o", color=BLUE, ms=4, linewidth=0.9, label="pooled, 95% video CI"),
               Line2D([], [], marker="D", color="white", mec=VERMILLION, ms=4, linewidth=0, label="balanced prior"),
               Line2D([], [], color=BLUE, linestyle=(0, (1, 1.5)), linewidth=0.8, label=f"{ctrl['recipe']} pooled"),
               Line2D([], [], color=VERMILLION, linestyle=(0, (4, 2)), linewidth=0.8,
                      label=f"{ctrl['recipe']} balanced")]
    ax.legend(handles=handles, ncols=2, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    return _save(fig, "fig_recipes.pdf", out_dir)


def fig_models(d: dict, out_dir: Path) -> Path:
    rows = d["rows"]
    fig, ax = plt.subplots(figsize=(COL_W, 1.6), layout="constrained")
    for y, r in enumerate(rows):
        chosen = r["exp_id"] == d["chosen"]
        c = BLUE if r["all_folds"] else VERMILLION
        ax.plot(r["ci"], [y, y], color=c, linewidth=1.0, solid_capstyle="butt", zorder=2)
        ax.plot(r["macro_f1"], y, "o", ms=5.5 if chosen else 4.2, color=c if r["all_folds"] else "white",
                mec=INK if chosen else c, mew=1.4 if chosen else 1.0, zorder=3)
        ax.annotate(f3(r["macro_f1"]), (r["ci"][1], y), xytext=(3, 0), textcoords="offset points", va="center",
                    fontsize=6.5, fontweight="bold" if chosen else "normal")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["label"] + (" (selected)" if r["exp_id"] == d["chosen"] else "") for r in rows])
    for t, r in zip(ax.get_yticklabels(), rows):
        if r["exp_id"] == d["chosen"]:
            t.set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    lo, hi = min(r["ci"][0] for r in rows), max(r["ci"][1] for r in rows)
    ax.set_xlim(lo - 0.02, hi + 0.05)
    ax.set_xlabel("Pooled out-of-fold Macro F1 (95% video CI)")
    _value_grid(ax, "x")
    full = next(r for r in rows if r["all_folds"])
    part = next((r for r in rows if not r["all_folds"]), None)
    handles = [Line2D([], [], marker="o", color=BLUE, ms=4, linewidth=1.0,
                      label=f"all {len(full['folds'])} folds (n = {full['n']:,})")]
    if part:
        handles.append(Line2D([], [], marker="o", color=VERMILLION, mfc="white", ms=4, linewidth=1.0,
                              label=f"folds {min(part['folds'])}–{max(part['folds'])} (n = {part['n']:,})"))
    fig.legend(handles=handles, ncols=2, loc="outside lower center", handlelength=1.6)
    return _save(fig, "fig_models.pdf", out_dir)


def fig_confusion(d: dict, out_dir: Path) -> Path:
    cmap = LinearSegmentedColormap.from_list("recall", ["#ffffff", "#c6dbef", "#6baed6", "#4292c6"])
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.5), layout="constrained")
    im = None
    for k, (ax, (title, m, _), share) in enumerate(zip(axes, d["panels"], d["row_share"])):
        im = ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, str(m[i][j]), ha="center", va="center", fontsize=7,
                        fontweight="bold" if i == j else "normal")
        ax.set_title(title, fontsize=7.5, pad=3)
        ax.set_xticks(range(3))
        ax.set_xticklabels(LABELS, fontsize=6.5)
        ax.set_yticks(range(3))
        ax.set_yticklabels(LABELS if k == 0 else [], fontsize=6.5)
        ax.set_xlabel("Predicted", fontsize=7)
        if k == 0:
            ax.set_ylabel("Gold", fontsize=7)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_linewidth(0.5)
    cb = fig.colorbar(im, ax=list(axes), shrink=0.85, aspect=14, pad=0.02)
    cb.set_label("share of gold row", fontsize=6.5)
    cb.ax.tick_params(labelsize=6, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)
    return _save(fig, "fig_confusion.pdf", out_dir)


def fig_robustness(d: dict, out_dir: Path) -> Path:
    groups, cats = d["groups"], d["categories"]
    names = {"clean": "Clean\ntest", "noisy": "Noisy\ntest", "challenge": "Challenge\nset", **PHENOMENON_NAME}
    colors, hatches = [BLUE, YELLOW, PURPLE], ["", "//////", "...."]
    fig, ax = plt.subplots(figsize=(COL_W, 1.55), layout="constrained")
    w = 0.8 / len(groups)
    for gi, g in enumerate(groups):
        for ci, c in enumerate(cats):
            if c not in g["values"]:
                continue
            v, sd = g["values"][c]
            x = ci + (gi - (len(groups) - 1) / 2) * w
            ax.bar(x, v, width=w * 0.92, color=colors[gi], hatch=hatches[gi], edgecolor=INK, linewidth=0.4,
                   zorder=2)
            if sd is not None:
                ax.errorbar(x, v, yerr=sd, color=INK, elinewidth=0.6, capsize=1.2, capthick=0.6, zorder=3)
            if ci < 3:  # phenomenon bars carry no value labels; the text gives the key values
                ax.annotate(f3(v), (x, v + (sd or 0)), xytext=(0, 1.5), textcoords="offset points", ha="center",
                            va="bottom", rotation=90, fontsize=6.5)
    ax.axvline(2.5, color=INK, linewidth=0.5, linestyle=(0, (2, 2)))
    ax.text(2.6, 1.13, "challenge set by phenomenon", fontsize=6.5, style="italic", va="center")
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([names.get(c, c.replace("_", " ")) for c in cats], fontsize=6.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.2)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlim(-0.55, len(cats) - 0.45)
    ax.set_ylabel("Macro F1")
    _value_grid(ax)
    handles = [Patch(facecolor=colors[i], hatch=hatches[i], edgecolor=INK, linewidth=0.4, label=g["name"])
               for i, g in enumerate(groups)]
    ax.legend(handles=handles, ncols=3, loc="lower left", bbox_to_anchor=(-0.08, 1.0), borderaxespad=0.2,
              handleheight=1.0, handlelength=1.2, columnspacing=0.7, fontsize=6.3)
    return _save(fig, "fig_robustness.pdf", out_dir)


def fig_data(d: dict, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(COL_W, 1.05), layout="constrained")
    langs = list(d)
    for y, lang in enumerate(reversed(langs)):
        counts = d[lang]
        total = sum(counts.values())
        left = 0
        for c in LABELS:
            v = counts[c]
            ax.barh(y, v, left=left, height=0.62, color=CLASS_COLORS[c], hatch=CLASS_HATCH[c], edgecolor=INK,
                    linewidth=0.4)
            if v / total > 0.1:
                ax.text(left + v / 2, y, f"{v:,}", ha="center", va="center", fontsize=6.5,
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
            left += v
        ax.annotate(f"Against {counts['Against']:,}", (left, y), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=6.5)
    ax.set_yticks(range(len(langs)))
    ax.set_yticklabels([f"{lang} (n = {sum(d[lang].values()):,})" for lang in reversed(langs)])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Comments")
    ax.set_xlim(0, max(sum(v.values()) for v in d.values()) * 1.22)
    _value_grid(ax, "x")
    handles = [Patch(facecolor=CLASS_COLORS[c], hatch=CLASS_HATCH[c], edgecolor=INK, linewidth=0.4, label=c)
               for c in LABELS]
    ax.legend(handles=handles, ncols=3, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    return _save(fig, "fig_data.pdf", out_dir)


# ---------------------------------------------------------------- dry-run report
def describe(data: dict) -> list[str]:
    out = []
    rec = data["recipes"]
    out.append(f"fig_recipes.pdf (chosen {rec['chosen']}; R0 reference lines pooled {f3(rec['control']['macro_f1'])}, "
               f"balanced {f3(rec['control']['balanced'])})")
    for r in rec["rows"]:
        out.append(f"  {r['recipe']}: pooled {f3(r['macro_f1'])} [{f3(r['ci'][0])}, {f3(r['ci'][1])}], "
                   f"balanced {f3(r['balanced'])}, n = {r['n']}")
    mod = data["models"]
    out.append(f"fig_models.pdf (selected {mod['chosen']}; bottom to top)")
    for r in mod["rows"]:
        out.append(f"  {r['label']}: {f3(r['macro_f1'])} [{f3(r['ci'][0])}, {f3(r['ci'][1])}], n = {r['n']}, "
                   f"folds {r['folds']}{' (hollow)' if not r['all_folds'] else ''}")
    cf = data["confusion"]
    out.append(f"fig_confusion.pdf (orientation of stored dicts: {cf['orientation']}; plotted rows = gold, "
               f"cols = predicted, order {list(LABELS)})")
    for (title, m, mf1), share in zip(cf["panels"], cf["row_share"]):
        rec_diag = ", ".join(f"{c} {f3(share[i][i])}" for i, c in enumerate(LABELS))
        out.append(f"  {title}: {m}; recall {rec_diag}; Macro F1 {f3(mf1)}")
    rb = data["robustness"]
    out.append(f"fig_robustness.pdf (categories {rb['categories']})")
    for g in rb["groups"]:
        vals = ", ".join(f"{k} {f3(v)}" + (f" +/- {f3(sd)}" if sd is not None else "")
                         for k, (v, sd) in g["values"].items())
        out.append(f"  {g['name'].replace('±', '+/-')}: {vals}")
    out.append("fig_data.pdf")
    for lang, counts in data["data"].items():
        out.append(f"  {lang}: " + ", ".join(f"{c} {v}" for c, v in counts.items()) + f", total {sum(counts.values())}")
    return out


def collect(results_dir: Path = RESULTS) -> dict:
    cv = results_dir / "cv"
    return {"recipes": recipe_data(cv), "models": model_data(cv), "confusion": confusion_data(results_dir),
            "robustness": robustness_data(results_dir), "data": data_dist(results_dir)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", type=Path, default=RESULTS)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--limit", type=int, default=None, help="dry run: print the numbers each figure shows, draw nothing")
    args = p.parse_args(argv)
    READ.clear()
    data = collect(args.results_dir)
    if args.limit is not None:
        print("\n".join(describe(data)))
        print(f"read {len(READ)} results files; dry run, nothing drawn")
        return 0
    with plt.rc_context(STYLE):
        paths = [fig_recipes(data["recipes"], args.out_dir), fig_models(data["models"], args.out_dir),
                 fig_confusion(data["confusion"], args.out_dir), fig_robustness(data["robustness"], args.out_dir),
                 fig_data(data["data"], args.out_dir)]
    for path in paths:
        print("wrote", path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
