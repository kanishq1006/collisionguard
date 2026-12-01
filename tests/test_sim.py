import numpy as np
import pytest

from collisionguard.eval.metrics import compute_pareto_frontier
from collisionguard.sim.scheduler import (
    QueueScheduler,
    SimTask,
    SimulationMetrics,
    prepare_sim_tasks,
    simulate_random_holding_baseline,
    simulate_sweep,
)


def test_queue_scheduler_holding_and_dispatch():
    # Task 1 and Task 2 both touch "core.py" (conflict)
    # Task 3 touches "docs.md" (disjoint)
    t1 = SimTask(task_id="T1", arrival_time=0.0, duration_hours=2.0, modified_files=["core.py"])
    t2 = SimTask(task_id="T2", arrival_time=0.5, duration_hours=2.0, modified_files=["core.py"])
    t3 = SimTask(task_id="T3", arrival_time=1.0, duration_hours=1.0, modified_files=["docs.md"])

    # Threshold tau=0.5: T2 should be held until T1 finishes at t=2.0
    scheduler = QueueScheduler(tau=0.5)
    metrics = scheduler.run([t1, t2, t3])

    assert metrics.total_tasks == 3
    assert metrics.conflicts_avoided == 1
    assert metrics.unmitigated_conflicts == 0
    assert metrics.false_delay_incidents == 0
    assert pytest.approx(metrics.total_delay_hours, rel=1e-3) == 1.5  # T2 waited 2.0 - 0.5 = 1.5h
    assert pytest.approx(metrics.mean_delay_hours, rel=1e-3) == 0.5  # 1.5 / 3 tasks
    assert pytest.approx(metrics.max_delay_hours, rel=1e-3) == 1.5
    assert metrics.conflicts_avoided_pct == 100.0


def test_queue_scheduler_zero_delay_at_tau_1():
    t1 = SimTask(task_id="T1", arrival_time=0.0, duration_hours=2.0, modified_files=["core.py"])
    t2 = SimTask(task_id="T2", arrival_time=0.5, duration_hours=2.0, modified_files=["core.py"])

    # High threshold tau=1.0: no holding
    # Prob is 1.0, but if pairwise prob is 0.99 or tau > prob, no delay
    scheduler = QueueScheduler(tau=1.0, pairwise_probs={("T1", "T2"): 0.95})
    metrics = scheduler.run([t1, t2])

    assert metrics.total_delay_hours == 0.0
    assert metrics.conflicts_avoided == 0
    assert metrics.unmitigated_conflicts == 1
    assert metrics.conflicts_avoided_pct == 0.0


def test_queue_scheduler_empty_stream():
    scheduler = QueueScheduler(tau=0.5)
    metrics = scheduler.run([])
    assert metrics.total_tasks == 0
    assert metrics.total_delay_hours == 0.0


def test_simulate_sweep_and_pareto_frontier():
    t1 = SimTask(task_id="T1", arrival_time=0.0, duration_hours=3.0, modified_files=["app.py"])
    t2 = SimTask(task_id="T2", arrival_time=1.0, duration_hours=3.0, modified_files=["app.py"])
    t3 = SimTask(task_id="T3", arrival_time=1.5, duration_hours=2.0, modified_files=["app.py"])

    pairwise_probs = {
        ("T1", "T2"): 0.85,
        ("T1", "T3"): 0.75,
        ("T2", "T3"): 0.65,
    }

    sweep_results = simulate_sweep(
        tasks=[t1, t2, t3],
        tau_values=[0.1, 0.5, 0.7, 0.9],
        pairwise_probs=pairwise_probs,
    )
    assert len(sweep_results) == 4

    # Delay should decrease or stay flat as tau increases
    delays = [r.total_delay_hours for r in sweep_results]
    assert delays[0] >= delays[-1]

    frontier = compute_pareto_frontier(sweep_results)
    assert len(frontier) > 0
    # Every frontier point must have non-negative metrics
    for p in frontier:
        assert p.conflicts_avoided >= 0
        assert p.total_delay_hours >= 0.0


def test_simulate_random_holding_baseline():
    dummy_results = [
        SimulationMetrics(
            tau=0.5,
            total_tasks=10,
            unmitigated_conflicts=1,
            conflicts_avoided=4,
            false_delay_incidents=1,
            total_delay_hours=15.0,
            mean_delay_hours=1.5,
            max_delay_hours=3.0,
            conflicts_avoided_pct=80.0,
        ),
        SimulationMetrics(
            tau=1.0,
            total_tasks=10,
            unmitigated_conflicts=5,
            conflicts_avoided=0,
            false_delay_incidents=0,
            total_delay_hours=0.0,
            mean_delay_hours=0.0,
            max_delay_hours=0.0,
            conflicts_avoided_pct=0.0,
        ),
    ]

    random_metrics = simulate_random_holding_baseline([], dummy_results)
    assert len(random_metrics) == 2
    assert random_metrics[1].total_delay_hours == 0.0
    assert random_metrics[1].conflicts_avoided == 0
    assert random_metrics[0].total_delay_hours == 15.0


def test_cross_repo_tasks_never_block_or_conflict():
    """Concurrent tasks in different repositories must never block even at P=0.99."""
    t_a = SimTask(
        task_id="repo_a_task",
        arrival_time=0.0,
        duration_hours=5.0,
        modified_files=["src/app.py"],
        repo_url="https://github.com/org/repo-alpha",
    )
    t_b = SimTask(
        task_id="repo_b_task",
        arrival_time=1.0,
        duration_hours=4.0,
        modified_files=["src/app.py"],
        repo_url="https://github.com/org/repo-beta",
    )
    probs = {
        ("repo_a_task", "repo_b_task"): 0.99,
        ("repo_b_task", "repo_a_task"): 0.99,
    }
    gt = {("repo_a_task", "repo_b_task"), ("repo_b_task", "repo_a_task")}

    sched = QueueScheduler(tau=0.5, pairwise_probs=probs, ground_truth_conflicts=gt)
    assert sched._get_conflict_probability(t_a, t_b) == 0.0
    assert sched._has_ground_truth_conflict(t_a, t_b) is False

    metrics = sched.run([t_a, t_b])
    assert metrics.total_tasks == 2
    assert metrics.held_arrivals == 0
    assert metrics.mean_delay_hours == 0.0
    assert metrics.conflicts_avoided == 0
    assert metrics.unmitigated_conflicts == 0


def test_real_random_holding_baseline_nonempty_stream():
    """simulate_random_holding_baseline runs deterministic 5-seed SimPy sims on real tasks."""
    tasks = [
        SimTask("t0", arrival_time=0.0, duration_hours=4.0, modified_files=["a.py"], repo_url="r1"),
        SimTask("t1", arrival_time=0.5, duration_hours=3.0, modified_files=["a.py"], repo_url="r1"),
        SimTask("t2", arrival_time=1.0, duration_hours=3.5, modified_files=["b.py"], repo_url="r1"),
        SimTask("t3", arrival_time=1.5, duration_hours=2.5, modified_files=["a.py"], repo_url="r1"),
    ]
    probs = {
        ("t0", "t1"): 0.85,
        ("t1", "t0"): 0.85,
        ("t0", "t3"): 0.80,
        ("t3", "t0"): 0.80,
        ("t1", "t3"): 0.75,
        ("t3", "t1"): 0.75,
    }
    gt = {("t0", "t1"), ("t1", "t0"), ("t0", "t3"), ("t3", "t0")}
    sweep = simulate_sweep(tasks, tau_values=[0.2, 0.5, 1.0], pairwise_probs=probs, ground_truth_conflicts=gt)

    rand_a = simulate_random_holding_baseline(tasks, sweep, ground_truth_conflicts=gt, seed=42, n_seeds=5)
    rand_b = simulate_random_holding_baseline(tasks, sweep, ground_truth_conflicts=gt, seed=42, n_seeds=5)
    assert len(rand_a) == 3
    assert rand_a[0].to_dict() == rand_b[0].to_dict()
    # At tau=1.0 target has 0 held arrivals -> p_hold=0 -> 0 delay
    assert rand_a[2].mean_delay_hours == 0.0
    assert rand_a[2].held_arrivals == 0
    # When target holds tasks (p_hold > 0), real SimPy baseline also incurs positive holding/delay
    assert sweep[0].held_arrivals > 0
    assert rand_a[0].mean_delay_hours > 0.0


def test_run_simulation_eval_pairs_duration_clipping(tmp_path):
    """load_eval_pairs_stream clips PR durations to [0.25h, 48.0h] and writes sim_sweep.json."""
    import json
    import sys
    from pathlib import Path
    import pandas as pd

    scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from run_simulation import load_eval_pairs_stream, run_simulation_pipeline

    parquet_path = tmp_path / "oof_predictions.parquet"
    df = pd.DataFrame(
        [
            {
                "pair_id": "p1",
                "repo_url": "https://github.com/org/repo1",
                "pr_created_at_a": "2025-03-01T00:00:00Z",
                "pr_closed_at_a": "2025-03-01T00:01:00Z",  # 1 min -> clipped to 0.25h
                "pr_created_at_b": "2025-03-01T00:05:00Z",
                "pr_closed_at_b": "2025-03-10T00:05:00Z",  # 216h -> clipped to 48.0h
                "label": 1,
                "prob_cal": 0.85,
            },
            {
                "pair_id": "p2",
                "repo_url": "https://github.com/org/repo2",
                "pr_created_at_a": "2025-03-01T01:00:00Z",
                "pr_closed_at_a": "2025-03-01T03:00:00Z",  # 2.0h
                "pr_created_at_b": "2025-03-01T01:30:00Z",
                "pr_closed_at_b": "2025-03-01T04:30:00Z",  # 3.0h
                "label": 0,
                "prob_cal": 0.90,
            },
        ]
    )
    df.to_parquet(parquet_path, index=False)

    tasks, _, _, meta = load_eval_pairs_stream(parquet_path)
    assert meta["n_tasks"] == 4
    durations = sorted(t.duration_hours for t in tasks)
    assert durations[0] == 0.25
    assert durations[-1] == 48.0

    out_json = tmp_path / "sim_sweep.json"
    payload = run_simulation_pipeline(eval_pairs_path=parquet_path, output_path=out_json, tau_values=[0.0, 0.5, 1.0])
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(loaded["sweep"]) == 3
    assert len(loaded["random_baseline_sweep"]) == 3
    assert payload["operating_point_tau_0_50"]["queue_scheduler"]["tau"] == 0.5

