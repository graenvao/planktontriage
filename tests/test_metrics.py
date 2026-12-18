import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from planktontriage import metrics as M


def test_macro_f1_perfect_and_chance():
    y = np.array([0, 0, 1, 1, 2, 2])
    assert M.macro_f1(y, y, 3) == 1.0
    assert M.balanced_accuracy(y, y, 3) == 1.0
    assert M.macro_f1(y, np.zeros_like(y), 3) < 0.5


def test_auroc_auprc():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    assert M.auroc(scores, labels) == 1.0
    assert M.auprc(scores, labels) == 1.0
    assert M.auroc(scores[::-1], labels) == 0.0


def test_recall_at_k():
    retrieved = np.array([[1, 2, 0], [1, 1, 1]])
    assert M.recall_at_k(retrieved, np.array([0, 0]), k=3) == 0.5


def test_threshold_uses_given_scores_only():
    known = np.array([0.1, 0.2, 0.3])
    unfamiliar = np.array([0.7, 0.8, 0.9])
    t = M.select_threshold(known, unfamiliar)
    assert 0.3 < t <= 0.7


def test_risk_coverage_reviews_most_unfamiliar():
    rows = M.risk_coverage(
        unfamiliarity=np.array([0.9, 0.1, 0.2, 0.3]),
        correct=np.array([False, True, True, True]),
        is_unfamiliar=np.array([True, False, False, False]),
        review_rates=(0.0, 0.25),
    )
    assert rows[0]["unfamiliar_accepted"] == 1
    assert rows[1]["unfamiliar_accepted"] == 0
    assert rows[1]["accepted_known_accuracy"] == 1.0
