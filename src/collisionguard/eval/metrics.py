from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)

from collisionguard.conflict.calibration import compute_expected_calibration_error

if TYPE_CHECKING:
    # Annotation-only import: importing it at runtime closes the cycle
    # sim.scheduler -> data -> data.merge_replay -> eval -> eval.metrics -> sim.scheduler,
    # which made a bare `import collisionguard.sim` raise ImportError.
    from collisionguard.sim.scheduler import SimulationMetrics

logger = logging.getLogger(__name__)


def hit_at_k(
    ranked_lists: Sequence[Sequence[str]],
    ground_truths: Sequence[Iterable[str]],
    k: int = 10,
) -> float:
    """Fraction of tasks where at least one ground-truth file appears in top-K candidates."""
    hits: List[float] = []
    for ranked, gt in zip(ranked_lists, ground_truths):
        gt_set = set(gt)
        if not gt_set:
            continue
        hits.append(1.0 if any(f in gt_set for f in ranked[:k]) else 0.0)
    return float(np.mean(hits)) if hits else 0.0


def recall_at_k(
    ranked_lists: Sequence[Sequence[str]],
    ground_truths: Sequence[Iterable[str]],
    k: int = 10,
) -> float:
    """Mean fraction of each task's ground-truth modified files recovered in top-K."""
    recalls: List[float] = []
    for ranked, gt in zip(ranked_lists, ground_truths):
        gt_set = set(gt)
        if not gt_set:
            continue
        found = len(set(ranked[:k]) & gt_set)
        recalls.append(found / float(len(gt_set)))
    return float(np.mean(recalls)) if recalls else 0.0


def mean_average_precision(
    ranked_lists: Sequence[Sequence[str]],
    ground_truths: Sequence[Iterable[str]],
) -> float:
    """Compute Mean Average Precision (MAP) over Stage 1 candidate rankings."""
    aps: List[float] = []
    for ranked, gt in zip(ranked_lists, ground_truths):
        gt_set = set(gt)
        if not gt_set:
            continue
        hits = 0
        precision_sum = 0.0
        for rank_idx, f in enumerate(ranked, start=1):
            if f in gt_set:
                hits += 1
                precision_sum += hits / float(rank_idx)
        aps.append(precision_sum / float(len(gt_set)))
    return float(np.mean(aps)) if aps else 0.0


def mean_reciprocal_rank(
    ranked_lists: Sequence[Sequence[str]],
    ground_truths: Sequence[Iterable[str]],
) -> float:
    """Compute Mean Reciprocal Rank (MRR) of the first ground-truth file hit."""
    rrs: List[float] = []
    for ranked, gt in zip(ranked_lists, ground_truths):
        gt_set = set(gt)
        if not gt_set:
            continue
        rr = 0.0
        for rank_idx, f in enumerate(ranked, start=1):
            if f in gt_set:
                rr = 1.0 / float(rank_idx)
                break
        rrs.append(rr)
    return float(np.mean(rrs)) if rrs else 0.0


def compute_stage1_metrics(
    ranked_lists: Sequence[Sequence[str]],
    ground_truths: Sequence[Iterable[str]],
) -> Dict[str, float]:
    """Compute full Stage 1 localization benchmark suite (Hit@10/50, Recall@10, MAP, MRR)."""
    return {
        "hit_at_10": hit_at_k(ranked_lists, ground_truths, k=10),
        "hit_at_50": hit_at_k(ranked_lists, ground_truths, k=50),
        "recall_at_10": recall_at_k(ranked_lists, ground_truths, k=10),
        "map": mean_average_precision(ranked_lists, ground_truths),
        "mrr": mean_reciprocal_rank(ranked_lists, ground_truths),
    }


def recall_at_precision(
    y_true: np.ndarray | List[int],
    y_prob: np.ndarray | List[float],
    min_precision: float = 0.50,
) -> float:
    """Maximum recall achieved at or above `min_precision` on the PR curve."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if len(y_t) == 0 or np.sum(y_t) == 0:
        return 0.0
    precision, recall, _ = precision_recall_curve(y_t, y_p)
    valid = recall[precision >= float(min_precision)]
    return float(np.max(valid)) if len(valid) > 0 else 0.0


def compute_classification_metrics(
    y_true: np.ndarray | List[int],
    y_prob: np.ndarray | List[float],
) -> Dict[str, float]:
    """Compute classification and calibration metrics for conflict forecasting."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)

    if len(y_t) == 0:
        return {
            "roc_auc": 0.5,
            "pr_auc": 0.0,
            "ece": 0.0,
            "brier_score": 0.0,
            "recall_at_p50": 0.0,
        }

    # If single-class edge case, fall back safely
    if len(np.unique(y_t)) < 2:
        return {
            "roc_auc": 0.5,
            "pr_auc": float(np.mean(y_t)),
            "ece": float(np.mean(np.abs(y_t - y_p))),
            "brier_score": float(np.mean((y_t - y_p) ** 2)),
            "recall_at_p50": float(np.mean(y_t)),
        }

    roc_auc = float(roc_auc_score(y_t, y_p))
    pr_auc = float(average_precision_score(y_t, y_p))
    ece, _, _ = compute_expected_calibration_error(y_t, y_p, n_bins=10)
    brier = float(brier_score_loss(y_t, y_p))
    rec_p50 = recall_at_precision(y_t, y_p, min_precision=0.50)

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "ece": ece,
        "brier_score": brier,
        "recall_at_p50": rec_p50,
    }


def _group_cluster_indices(repo_urls: Sequence[str]) -> List[np.ndarray]:
    by_repo: Dict[str, List[int]] = {}
    for i, r in enumerate(repo_urls):
        by_repo.setdefault(str(r), []).append(i)
    return [np.array(idxs, dtype=int) for _, idxs in sorted(by_repo.items())]


def cluster_bootstrap_ci(
    y_true: np.ndarray | List[int],
    y_prob: np.ndarray | List[float],
    repo_urls: Sequence[str],
    metric_keys: Optional[Sequence[str]] = None,
    n_resamples: int = 1000,
    random_state: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Compute repository-cluster bootstrap 95% CIs (resampling whole repo_url clusters)."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    keys = list(metric_keys or ("roc_auc", "pr_auc", "ece", "brier_score", "recall_at_p50"))

    point = compute_classification_metrics(y_t, y_p)
    clusters = _group_cluster_indices(repo_urls)
    n_clusters = len(clusters)
    if n_clusters == 0:
        return {k: {"point": point[k], "ci_low": point[k], "ci_high": point[k]} for k in keys}

    rng = np.random.default_rng(random_state)
    samples: Dict[str, List[float]] = {k: [] for k in keys}

    for _ in range(n_resamples):
        sampled_c = rng.integers(0, n_clusters, size=n_clusters)
        boot_idx = np.concatenate([clusters[c] for c in sampled_c])
        y_b = y_t[boot_idx]
        if len(np.unique(y_b)) < 2:
            continue
        p_b = y_p[boot_idx]
        m = compute_classification_metrics(y_b, p_b)
        for k in keys:
            samples[k].append(m[k])

    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = samples[k]
        if vals:
            ci_low = float(np.percentile(vals, 2.5))
            ci_high = float(np.percentile(vals, 97.5))
        else:
            ci_low = ci_high = float(point[k])
        out[k] = {
            "point": float(point[k]),
            "ci_low": ci_low,
            "ci_high": ci_high,
        }
    return out


def paired_cluster_bootstrap_test(
    y_true: np.ndarray | List[int],
    y_prob_a: np.ndarray | List[float],
    y_prob_b: np.ndarray | List[float],
    repo_urls: Sequence[str],
    metric_key: str = "pr_auc",
    n_resamples: int = 1000,
    random_state: int = 42,
) -> Dict[str, float]:
    """Paired repository-cluster bootstrap delta CI and two-sided p-value (Model A - Model B)."""
    y_t = np.asarray(y_true, dtype=int)
    p_a = np.clip(np.asarray(y_prob_a, dtype=float), 0.0, 1.0)
    p_b = np.clip(np.asarray(y_prob_b, dtype=float), 0.0, 1.0)

    obs_a = compute_classification_metrics(y_t, p_a)[metric_key]
    obs_b = compute_classification_metrics(y_t, p_b)[metric_key]
    delta_obs = float(obs_a - obs_b)

    clusters = _group_cluster_indices(repo_urls)
    n_clusters = len(clusters)
    if n_clusters < 2:
        # Same numeric-only schema as the other return paths: callers round every value,
        # and a string "metric" entry here crashed run_pipeline.py on single-repo eval sets.
        return {
            "delta": delta_obs,
            "ci_low": delta_obs,
            "ci_high": delta_obs,
            "p_value": 1.0,
        }

    rng = np.random.default_rng(random_state)
    deltas: List[float] = []
    for _ in range(n_resamples):
        sampled_c = rng.integers(0, n_clusters, size=n_clusters)
        boot_idx = np.concatenate([clusters[c] for c in sampled_c])
        y_boot = y_t[boot_idx]
        if len(np.unique(y_boot)) < 2:
            continue
        m_a = compute_classification_metrics(y_boot, p_a[boot_idx])[metric_key]
        m_b = compute_classification_metrics(y_boot, p_b[boot_idx])[metric_key]
        deltas.append(float(m_a - m_b))

    if not deltas:
        return {
            "delta": delta_obs,
            "ci_low": delta_obs,
            "ci_high": delta_obs,
            "p_value": 1.0,
        }

    arr = np.asarray(deltas, dtype=float)
    ci_low = float(np.percentile(arr, 2.5))
    ci_high = float(np.percentile(arr, 97.5))
    # Two-sided bootstrap p-value: twice the smaller tail beyond zero
    p_le = float(np.mean(arr <= 0.0))
    p_ge = float(np.mean(arr >= 0.0))
    p_val = float(min(1.0, 2.0 * min(p_le, p_ge)))

    return {
        "delta": delta_obs,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_val,
    }


def compute_pareto_frontier(results: List[SimulationMetrics]) -> List[SimulationMetrics]:
    """Extract non-dominated Pareto optimal simulation operating points.

    An operating point A dominates B if:
    - conflicts_avoided(A) >= conflicts_avoided(B) AND
    - total_delay_hours(A) <= total_delay_hours(B)
    with at least one strict inequality.
    """
    if not results:
        return []

    pareto_points: List[SimulationMetrics] = []
    for candidate in results:
        is_dominated = False
        for other in results:
            if candidate is other:
                continue
            better_or_equal_avoided = other.conflicts_avoided >= candidate.conflicts_avoided
            better_or_equal_delay = other.total_delay_hours <= candidate.total_delay_hours
            strictly_better = (
                other.conflicts_avoided > candidate.conflicts_avoided
                or other.total_delay_hours < candidate.total_delay_hours
            )

            if better_or_equal_avoided and better_or_equal_delay and strictly_better:
                is_dominated = True
                break

        if not is_dominated:
            pareto_points.append(candidate)

    # Sort frontier by increasing delay hours (and increasing conflicts avoided)
    pareto_points.sort(key=lambda m: (m.total_delay_hours, m.conflicts_avoided))
    return pareto_points
