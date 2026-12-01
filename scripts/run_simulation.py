#!/usr/bin/env python3
"""
CollisionGuard — SimPy Discrete-Event Scheduling Replay & Pareto Sweep.

Replays concurrent PR task arrivals using either real evaluation pairs
(``outputs/oof_predictions.parquet`` or labeled pairs Parquet) or a
deterministic synthetic workload (``--synthetic``), sweeps holding
thresholds ``tau in [0.00, 1.00]`` (step 0.05), compares against a real
SimPy random-holding baseline, and exports results to JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from collisionguard.eval.metrics import compute_pareto_frontier
from collisionguard.sim.scheduler import (
    SimTask,
    SimulationMetrics,
    simulate_random_holding_baseline,
    simulate_sweep,
)

MIN_DURATION_HOURS = 0.25
MAX_DURATION_HOURS = 48.0
DEFAULT_DURATION_HOURS = 2.0
DEFAULT_TAU_VALUES = [round(0.05 * i, 2) for i in range(21)]


def _parse_timestamp(value: Any) -> Optional[pd.Timestamp]:
    """Parse a timestamp value into UTC pandas Timestamp, returning None if invalid."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        ts = pd.to_datetime(value, utc=True, errors="coerce")
        if pd.isna(ts):
            return None
        return ts
    except Exception:
        return None


def _compute_clipped_duration_hours(
    created_ts: Optional[pd.Timestamp],
    closed_ts: Optional[pd.Timestamp],
) -> float:
    """Compute task execution duration in hours clipped to [0.25h, 48.0h]."""
    if created_ts is None or closed_ts is None:
        return DEFAULT_DURATION_HOURS
    hours = (closed_ts - created_ts).total_seconds() / 3600.0
    if not np.isfinite(hours):
        return DEFAULT_DURATION_HOURS
    return float(np.clip(hours, MIN_DURATION_HOURS, MAX_DURATION_HOURS))


def _make_task_key(
    row: pd.Series,
    side: str,
    pair_idx: int,
) -> str:
    """Build a stable unique identifier for side 'a' or 'b' of a pair row."""
    repo = str(row.get("repo_url", "") or "unknown_repo")
    tid_col = f"task_id_{side}"
    if tid_col in row and pd.notna(row[tid_col]) and str(row[tid_col]).strip():
        return f"{repo}::{str(row[tid_col]).strip()}"

    pr_num_col = f"pr_number_{side}"
    if pr_num_col in row and pd.notna(row[pr_num_col]):
        return f"{repo}::pr_{row[pr_num_col]}"

    created_col = f"pr_created_at_{side}"
    if created_col in row and pd.notna(row[created_col]) and str(row[created_col]).strip():
        return f"{repo}::{str(row[created_col]).strip()}"

    pair_id = str(row.get("pair_id", f"pair_{pair_idx}") or f"pair_{pair_idx}")
    return f"{repo}::{pair_id}_{side}"


def _pick_prob_column(df: pd.DataFrame, preferred: str) -> str:
    """Select the best available predicted probability column."""
    for col in (preferred, "prob_cal", "prob_raw", "prob"):
        if col in df.columns and df[col].notna().any():
            return col
    raise ValueError(
        f"No valid probability column found in eval-pairs columns: {list(df.columns)}"
    )


def _pick_label_column(df: pd.DataFrame) -> str:
    """Select the ground-truth binary conflict label column."""
    for col in ("label", "is_conflict"):
        if col in df.columns:
            return col
    raise ValueError(
        f"No ground-truth label column ('label' or 'is_conflict') found in columns: {list(df.columns)}"
    )


def load_eval_pairs_stream(
    eval_pairs_path: str | Path,
    prob_col: str = "prob_cal",
) -> Tuple[List[SimTask], Dict[Tuple[str, str], float], Set[Tuple[str, str]], Dict[str, Any]]:
    """Load real PR stream, pairwise OOF probabilities, and labels from Parquet."""
    df = pd.read_parquet(eval_pairs_path)
    if df.empty:
        return [], {}, set(), {"source": str(eval_pairs_path), "n_pairs": 0, "n_tasks": 0, "n_repos": 0}

    used_prob_col = _pick_prob_column(df, prob_col)
    label_col = _pick_label_column(df)

    # First pass: collect per-task raw timestamps and metadata.
    task_records: Dict[str, Dict[str, Any]] = {}
    parsed_timestamps: List[pd.Timestamp] = []

    pair_entries: List[Tuple[str, str, float, int]] = []
    for idx, row in df.iterrows():
        repo_url = str(row.get("repo_url", "") or "unknown_repo")
        key_a = _make_task_key(row, "a", int(idx))
        key_b = _make_task_key(row, "b", int(idx))

        for side, key in (("a", key_a), ("b", key_b)):
            created_ts = _parse_timestamp(row.get(f"pr_created_at_{side}"))
            if created_ts is None:
                created_ts = _parse_timestamp(row.get("t0"))
            closed_ts = _parse_timestamp(row.get(f"pr_closed_at_{side}"))
            if closed_ts is None:
                closed_ts = _parse_timestamp(row.get(f"merged_at_{side}"))
            if created_ts is not None:
                parsed_timestamps.append(created_ts)

            duration_h = _compute_clipped_duration_hours(created_ts, closed_ts)
            if key not in task_records:
                task_records[key] = {
                    "task_id": key,
                    "repo_url": repo_url,
                    "created_ts": created_ts,
                    "duration_hours": duration_h,
                }
            else:
                # Keep earliest arrival timestamp and valid measured duration if available.
                existing = task_records[key]
                if existing["created_ts"] is None and created_ts is not None:
                    existing["created_ts"] = created_ts
                if existing["duration_hours"] == DEFAULT_DURATION_HOURS and duration_h != DEFAULT_DURATION_HOURS:
                    existing["duration_hours"] = duration_h

        prob_val = row.get(used_prob_col)
        prob = float(np.clip(float(prob_val), 0.0, 1.0)) if pd.notna(prob_val) else 0.0
        label = int(row.get(label_col, 0) or 0)
        pair_entries.append((key_a, key_b, prob, label))

    origin_ts = min(parsed_timestamps) if parsed_timestamps else pd.Timestamp(datetime(2025, 1, 1), tz="UTC")

    tasks: List[SimTask] = []
    for key, rec in task_records.items():
        if rec["created_ts"] is not None:
            arrival_h = max(0.0, (rec["created_ts"] - origin_ts).total_seconds() / 3600.0)
        else:
            arrival_h = 0.0
        tasks.append(
            SimTask(
                task_id=key,
                arrival_time=float(arrival_h),
                duration_hours=float(rec["duration_hours"]),
                modified_files=[],
                repo_url=rec["repo_url"],
            )
        )
    tasks.sort(key=lambda t: (t.arrival_time, t.task_id))

    pairwise_probs: Dict[Tuple[str, str], float] = {}
    ground_truth_conflicts: Set[Tuple[str, str]] = set()
    for key_a, key_b, prob, label in pair_entries:
        pair_fwd = (key_a, key_b)
        pair_rev = (key_b, key_a)
        # Keep the max predicted risk if a pair appears multiple times.
        prev = pairwise_probs.get(pair_fwd, 0.0)
        best_prob = max(prev, prob)
        pairwise_probs[pair_fwd] = best_prob
        pairwise_probs[pair_rev] = best_prob
        if label == 1:
            ground_truth_conflicts.add(pair_fwd)
            ground_truth_conflicts.add(pair_rev)

    meta = {
        "mode": "eval_pairs",
        "source": str(eval_pairs_path),
        "prob_column": used_prob_col,
        "label_column": label_col,
        "n_pairs": int(len(df)),
        "n_tasks": int(len(tasks)),
        "n_repos": int(len({t.repo_url for t in tasks})),
        "n_conflict_pairs": int(len(ground_truth_conflicts) // 2),
        "origin_timestamp": origin_ts.isoformat(),
        "duration_clip_hours": [MIN_DURATION_HOURS, MAX_DURATION_HOURS],
    }
    return tasks, pairwise_probs, ground_truth_conflicts, meta


def generate_synthetic_workload(
    n_tasks: int = 80,
    n_repos: int = 4,
    seed: int = 42,
) -> Tuple[List[SimTask], Dict[Tuple[str, str], float], Set[Tuple[str, str]], Dict[str, Any]]:
    """Generate a deterministic multi-repo synthetic PR workload for smoke tests."""
    rng = np.random.default_rng(seed)
    tasks: List[SimTask] = []
    current_time = 0.0
    repos = [f"https://github.com/org/repo-{i}" for i in range(max(1, n_repos))]
    file_pool = [f"src/module_{i}.py" for i in range(18)] + ["pyproject.toml", "src/utils.py"]

    for i in range(n_tasks):
        current_time += float(rng.exponential(scale=1.2))
        duration = float(np.clip(rng.lognormal(mean=0.9, sigma=0.6), MIN_DURATION_HOURS, MAX_DURATION_HOURS))
        repo_url = repos[i % len(repos)]
        n_files = int(rng.integers(1, 4))
        mod_files = list(rng.choice(file_pool, size=n_files, replace=False))
        tasks.append(
            SimTask(
                task_id=f"syn_task_{i:04d}",
                arrival_time=current_time,
                duration_hours=duration,
                modified_files=mod_files,
                repo_url=repo_url,
            )
        )

    pairwise_probs: Dict[Tuple[str, str], float] = {}
    ground_truth_conflicts: Set[Tuple[str, str]] = set()
    for i in range(len(tasks)):
        for j in range(i + 1, len(tasks)):
            t1, t2 = tasks[i], tasks[j]
            if t1.repo_url != t2.repo_url:
                continue
            overlap = len(set(t1.modified_files) & set(t2.modified_files))
            if overlap > 0:
                is_conflict = bool(rng.random() < (0.65 if overlap > 1 else 0.40))
                prob = float(
                    np.clip(
                        rng.beta(5.0, 2.0) if is_conflict else rng.beta(2.0, 5.0),
                        0.02,
                        0.98,
                    )
                )
            else:
                is_conflict = bool(rng.random() < 0.03)
                prob = float(np.clip(rng.beta(1.2, 8.0), 0.01, 0.90))
            pairwise_probs[(t1.task_id, t2.task_id)] = prob
            pairwise_probs[(t2.task_id, t1.task_id)] = prob
            if is_conflict:
                ground_truth_conflicts.add((t1.task_id, t2.task_id))
                ground_truth_conflicts.add((t2.task_id, t1.task_id))

    meta = {
        "mode": "synthetic",
        "source": "synthetic",
        "n_pairs": int(len(pairwise_probs) // 2),
        "n_tasks": int(len(tasks)),
        "n_repos": int(len(repos)),
        "n_conflict_pairs": int(len(ground_truth_conflicts) // 2),
        "seed": int(seed),
    }
    return tasks, pairwise_probs, ground_truth_conflicts, meta


def _find_tau_entry(
    metrics_list: List[SimulationMetrics],
    target_tau: float = 0.50,
) -> Optional[Dict[str, Any]]:
    """Return dict for the metric closest to target_tau."""
    if not metrics_list:
        return None
    best = min(metrics_list, key=lambda m: abs(m.tau - target_tau))
    return best.to_dict()


def run_simulation_pipeline(
    eval_pairs_path: Optional[str | Path] = None,
    output_path: str | Path = "outputs/sim_sweep.json",
    synthetic: bool = False,
    n_tasks: int = 80,
    seed: int = 42,
    prob_col: str = "prob_cal",
    tau_values: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Execute SimPy sweep, random baseline, Pareto extraction, and JSON export."""
    taus = tau_values if tau_values is not None else list(DEFAULT_TAU_VALUES)

    if synthetic or eval_pairs_path is None:
        tasks, pairwise_probs, ground_truth, meta = generate_synthetic_workload(
            n_tasks=n_tasks, seed=seed
        )
    else:
        tasks, pairwise_probs, ground_truth, meta = load_eval_pairs_stream(
            eval_pairs_path, prob_col=prob_col
        )

    sweep_results = simulate_sweep(
        tasks=tasks,
        tau_values=taus,
        pairwise_probs=pairwise_probs,
        ground_truth_conflicts=ground_truth,
    )
    pareto_results = compute_pareto_frontier(sweep_results)
    random_baseline_results = simulate_random_holding_baseline(
        tasks=tasks,
        target_results=sweep_results,
        ground_truth_conflicts=ground_truth,
        seed=seed,
        n_seeds=5,
    )

    payload: Dict[str, Any] = {
        "metadata": {
            **meta,
            "tau_grid": taus,
            "n_random_baseline_seeds": 5,
        },
        "operating_point_tau_0_50": {
            "queue_scheduler": _find_tau_entry(sweep_results, 0.50),
            "random_baseline": _find_tau_entry(random_baseline_results, 0.50),
        },
        "sweep": [m.to_dict() for m in sweep_results],
        "random_baseline_sweep": [m.to_dict() for m in random_baseline_results],
        "pareto_frontier": [m.to_dict() for m in pareto_results],
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CollisionGuard SimPy Conflict-Aware Scheduling Replay & Pareto Sweep"
    )
    parser.add_argument(
        "--eval-pairs",
        type=str,
        default=None,
        help="Path to OOF predictions or labeled pairs Parquet (e.g., outputs/oof_predictions.parquet)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/sim_sweep.json",
        help="Destination JSON path for sweep results (default: outputs/sim_sweep.json)",
    )
    parser.add_argument(
        "--prob-col",
        type=str,
        default="prob_cal",
        help="Probability column name in --eval-pairs (default: prob_cal)",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run on deterministic synthetic multi-repo PR stream instead of real pairs",
    )
    parser.add_argument("--n-tasks", type=int, default=80, help="Number of tasks in synthetic mode")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    if not args.synthetic and not args.eval_pairs:
        default_oof = Path("outputs/oof_predictions.parquet")
        if default_oof.exists():
            args.eval_pairs = str(default_oof)
        else:
            parser.error("Provide --eval-pairs <path> or --synthetic")

    payload = run_simulation_pipeline(
        eval_pairs_path=args.eval_pairs,
        output_path=args.output,
        synthetic=args.synthetic,
        n_tasks=args.n_tasks,
        seed=args.seed,
        prob_col=args.prob_col,
    )
    op = payload["operating_point_tau_0_50"]["queue_scheduler"] or {}
    rnd = payload["operating_point_tau_0_50"]["random_baseline"] or {}
    op_total = int(op.get("conflicts_avoided", 0)) + int(op.get("unmitigated_conflicts", 0))
    print(f"Saved simulation sweep ({len(payload['sweep'])} tau points) -> {args.output}")
    print(
        f"tau=0.50: avoided={op.get('conflicts_avoided', 0)}/{op_total} "
        f"({op.get('conflicts_avoided_pct', 0.0):.1f}%), "
        f"mean_delay={op.get('mean_delay_hours', 0.0):.2f}h | "
        f"random_avoided={rnd.get('conflicts_avoided', 0)} "
        f"({rnd.get('conflicts_avoided_pct', 0.0):.1f}%)"
    )


if __name__ == "__main__":
    main()
