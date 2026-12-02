import importlib.util
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gold_check_kappa", ROOT / "scripts" / "gold_check_kappa.py")
gck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gck)


def _expand(matrix):
    gold, pred = [], []
    for i, row in enumerate(matrix):
        for j, c in enumerate(row):
            gold += [i] * c
            pred += [j] * c
    return gold, pred


def test_kappa_matches_sklearn():
    m = [[142, 17, 19], [10, 49, 1], [17, 24, 24]]
    g, p = _expand(m)
    assert gck.kappa_from_confusion(m) == round(cohen_kappa_score(g, p), 4)


def test_kappa_perfect_and_undefined():
    assert gck.kappa_from_confusion([[5, 0], [0, 5]]) == 1.0
    assert gck.kappa_from_confusion([[0, 0], [0, 0]]) is None
    assert gck.kappa_from_confusion([[4, 0], [0, 0]]) is None  # one class only: expected agreement 1


def test_compute_skips_subsets_without_matrix():
    data = {"annotators": {"a": {"x": {"n": 2, "accuracy": 1.0, "confusion_matrix": {"matrix": [[1, 0], [0, 1]]}},
                                 "y": {"n_expected": 3, "status": "missing"}},
                           "b": {}}}
    out = gck.compute(data, limit=1)
    assert list(out) == ["a"]
    assert out["a"] == {"x": {"n": 2, "cohen_kappa": 1.0, "accuracy": 1.0}}
