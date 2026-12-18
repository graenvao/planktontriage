"""Evaluation metrics implemented without sklearn (not in the local env)."""
from __future__ import annotations

import numpy as np


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return float(np.mean(f1s))


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    recalls = []
    for c in range(n_classes):
        mask = y_true == c
        if mask.sum():
            recalls.append(float(np.mean(y_pred[mask] == c)))
    return float(np.mean(recalls)) if recalls else 0.0


def per_class_recall(y_true, y_pred, n_classes):
    out = []
    for c in range(n_classes):
        mask = y_true == c
        out.append(float(np.mean(y_pred[mask] == c)) if mask.sum() else None)
    return out


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUROC where label 1 = positive (unfamiliar), higher score = more unfamiliar."""
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    pos = labels == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def auprc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Tie-grouped average precision.

    All items sharing a score enter at the same threshold, so AP is
    invariant to ordering within ties (unlike per-item step AP).
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    n_pos = int((labels == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    s_sorted, lab = scores[order], labels[order]
    ap, prev_recall, tp, fp, i = 0.0, 0.0, 0, 0, 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        group = lab[i:j + 1]
        tp += int((group == 1).sum())
        fp += int((group == 0).sum())
        recall = tp / n_pos
        if recall > prev_recall:
            ap += (tp / (tp + fp)) * (recall - prev_recall)
            prev_recall = recall
        i = j + 1
    return float(ap)


def recall_at_k(retrieved_labels: np.ndarray, y_true: np.ndarray, k: int = 3) -> float:
    """Fraction of queries with at least one same-class item in top-k retrieved."""
    hits = [y_true[i] in retrieved_labels[i, :k] for i in range(len(y_true))]
    return float(np.mean(hits)) if hits else 0.0


def _coverage_row(policy, reviewed, correct, is_unfamiliar):
    accepted = ~reviewed
    acc_known = accepted & (~is_unfamiliar)
    n_review = int(reviewed.sum())
    caught = int(np.sum(reviewed & is_unfamiliar))
    return {
        "policy": policy,
        "reviewed": n_review,
        "review_rate": float(reviewed.mean()) if len(reviewed) else 0.0,
        "coverage": float(accepted.mean()) if len(accepted) else 0.0,
        "accepted": int(accepted.sum()),
        # Overall: accepted unfamiliar count as errors (correct=False).
        "accepted_overall_accuracy": float(correct[accepted].mean()) if accepted.sum() else None,
        "accepted_known_accuracy": float(correct[acc_known].mean()) if acc_known.sum() else None,
        "unfamiliar_accepted": int(np.sum(accepted & is_unfamiliar)),
        "unfamiliar_total": int(np.sum(is_unfamiliar)),
        "unfamiliar_caught_in_review": caught,
        "known_reviewed": int(np.sum(reviewed & (~is_unfamiliar))),
        # Workload/yield: fraction of reviewed items that were unfamiliar,
        # and fraction of all unfamiliar caught.
        "review_yield_unfamiliar_fraction": caught / n_review if n_review else None,
        "unfamiliar_catch_rate": caught / int(np.sum(is_unfamiliar)) if is_unfamiliar.sum() else None,
    }


def risk_coverage(unfamiliarity: np.ndarray, correct: np.ndarray,
                  is_unfamiliar: np.ndarray, review_rates=(0.0, 0.1, 0.2, 0.3, 0.5),
                  frozen_threshold: float | None = None):
    """Review-rate policies (most unfamiliar first) plus, separately, the
    frozen-threshold policy actually deployed. The frozen row is NOT one
    of the review-rate rows even if rates coincide."""
    unfamiliarity = np.asarray(unfamiliarity, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    is_unfamiliar = np.asarray(is_unfamiliar, dtype=bool)
    order = np.argsort(-unfamiliarity, kind="mergesort")
    n = len(unfamiliarity)
    rows = []
    for rate in review_rates:
        reviewed = np.zeros(n, dtype=bool)
        reviewed[order[:int(round(rate * n))]] = True
        rows.append(_coverage_row(f"review_rate_{rate}", reviewed, correct, is_unfamiliar))
    if frozen_threshold is not None:
        rows.append(_coverage_row("frozen_threshold",
                                  unfamiliarity >= frozen_threshold,
                                  correct, is_unfamiliar))
    return rows


def joint_clustered_bootstrap(y_known, pred_known, scores_known, scores_unfamiliar,
                              samples_known, samples_unfamiliar, threshold,
                              n_classes, reps=1000, seed=20261219):
    """Joint sample-clustered bootstrap.

    The union of test sample IDs is resampled ONCE per replicate; a
    sample drawn k times contributes its known AND unfamiliar images
    k times, preserving shared-sample multiplicity/correlation.
    """
    from collections import Counter, defaultdict
    rng = np.random.default_rng(seed)
    known_by, unf_by = defaultdict(list), defaultdict(list)
    for i, s in enumerate(samples_known):
        known_by[s].append(i)
    for i, s in enumerate(samples_unfamiliar):
        unf_by[s].append(i)
    union = sorted(set(known_by) | set(unf_by))
    f1s, aurocs, fars = [], [], []
    while len(f1s) < reps:
        drawn = Counter(rng.choice(union, len(union)).tolist())
        if not any(s in known_by for s in drawn) or not any(s in unf_by for s in drawn):
            continue  # degenerate replicate: no known or no unfamiliar images
        k_idx = np.concatenate([known_by[s] * c for s, c in drawn.items() if s in known_by])
        u_idx = np.concatenate([unf_by[s] * c for s, c in drawn.items() if s in unf_by])
        f1s.append(macro_f1(np.asarray(y_known)[k_idx], np.asarray(pred_known)[k_idx], n_classes))
        s = np.concatenate([np.asarray(scores_known)[k_idx],
                            np.asarray(scores_unfamiliar)[u_idx]])
        lab = np.array([0] * len(k_idx) + [1] * len(u_idx))
        aurocs.append(auroc(s, lab))
        fars.append(float(np.mean(np.asarray(scores_unfamiliar)[u_idx] < threshold)))

    def ci(values):
        lo, hi = np.percentile(values, [2.5, 97.5])
        return {"ci95": [float(lo), float(hi)],
                "bootstrap_median": float(np.median(values))}

    return {"reps": reps, "unit": "water sample (joint known+unfamiliar union)",
            "seed": seed, "n_union_samples": len(union),
            "known_macro_f1": ci(f1s), "unknown_auroc": ci(aurocs),
            "false_accept_rate_unfamiliar": ci(fars)}


def per_unfamiliar_class(items, scores, preds, known_classes, threshold,
                         known_scores):
    """Per withheld-class breakdown vs the known pool of same split."""
    from collections import Counter
    out = {}
    for cls in sorted({i["class"] for i in items}):
        idx = np.array([j for j, i in enumerate(items) if i["class"] == cls])
        s = np.asarray(scores)[idx]
        accepted = s < threshold
        wrong = Counter(known_classes[int(preds[j])] for j in idx)
        top_class, top_n = wrong.most_common(1)[0]
        out[cls] = {
            "n_images": int(len(idx)),
            "n_samples": len({items[j].get("sample") for j in idx}) if items[idx[0]].get("sample") else None,
            "auroc_vs_known_pool": auroc(
                np.concatenate([known_scores, s]),
                np.array([0] * len(known_scores) + [1] * len(s))),
            "false_accept_count": int(accepted.sum()),
            "false_accept_rate": float(accepted.mean()),
            "top_wrong_known_class": top_class,
            "top_wrong_known_count": int(top_n),
        }
    if out:
        out["_macro_false_accept_rate"] = float(np.mean(
            [v["false_accept_rate"] for v in out.values()]))
    return out


def select_threshold(scores_known: np.ndarray, scores_unfamiliar: np.ndarray) -> float:
    """Threshold maximising Youden's J on validation scores only.

    Higher score = more unfamiliar; flag for review when score >= threshold.
    """
    candidates = np.unique(np.concatenate([scores_known, scores_unfamiliar]))
    best_t, best_j = float(candidates[0]), -2.0
    for t in candidates:
        tpr = float(np.mean(scores_unfamiliar >= t))
        fpr = float(np.mean(scores_known >= t))
        j = tpr - fpr
        if j > best_j:
            best_j, best_t = j, float(t)
    return best_t
