"""Tests for scripts/run_transfer.py and scripts/plot_results.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from collisionguard.data.dataset import ConcurrentTaskPair, TaskRecord
from plot_results import generate_all_figures
from run_transfer import (
    generate_synthetic_transfer_data,
    partition_same_to_cross_zero_overlap,
    run_transfer_evaluation,
)


def _pair(pair_id: str, repo_url: str, ag_a: str, ag_b: str, conflict: bool = False) -> ConcurrentTaskPair:
    return ConcurrentTaskPair(
        pair_id=pair_id,
        repo_url=repo_url,
        task_a=TaskRecord(
            task_id=f"{pair_id}_a",
            repo_url=repo_url,
            head_sha=f"sha_{pair_id}_a",
            issue_id=f"iss_{pair_id}_a",
            issue_title="Fix login validation",
            issue_body="Fix login validation inside src/auth.py",
            issue_created_at=pd.Timestamp("2025-02-01T10:00:00Z"),
            pr_created_at=pd.Timestamp("2025-02-02T10:00:00Z"),
            pr_closed_at=pd.Timestamp("2025-02-02T12:00:00Z"),
            modified_files=["src/auth.py"],
            agent_id=ag_a,
        ),
        task_b=TaskRecord(
            task_id=f"{pair_id}_b",
            repo_url=repo_url,
            head_sha=f"sha_{pair_id}_b",
            issue_id=f"iss_{pair_id}_b",
            issue_title="Update auth token check",
            issue_body="Update token verification logic",
            issue_created_at=pd.Timestamp("2025-02-01T11:00:00Z"),
            pr_created_at=pd.Timestamp("2025-02-02T11:00:00Z"),
            pr_closed_at=pd.Timestamp("2025-02-02T13:00:00Z"),
            modified_files=["src/auth.py" if conflict else "src/cli.py"],
            agent_id=ag_b,
        ),
        overlap_duration_hours=1.0,
        label=1 if conflict else 0,
        conflict_files=["src/auth.py"] if conflict else [],
    )


def test_same_to_cross_zero_repo_overlap_filtering():
    """Overlapping repositories between same-agent and cross-agent splits are strictly eliminated."""
    pairs = [
        _pair("s1", "repo/same-only-1", "codex", "codex", True),
        _pair("s2", "repo/same-only-1", "codex", "codex", False),
        _pair("s3", "repo/same-only-2", "copilot", "copilot", False),
        _pair("s4", "repo/same-only-2", "copilot", "copilot", True),
        _pair("s5", "repo/same-only-3", "devin", "devin", False),
        _pair("s6", "repo/shared", "codex", "codex", True),
        _pair("c1", "repo/cross-only-1", "codex", "devin", True),
        _pair("c2", "repo/shared", "codex", "claude_code", False),
    ]
    train_same, test_cross, audit = partition_same_to_cross_zero_overlap(pairs)

    train_repos = {p.repo_url for p in train_same}
    test_repos = {p.repo_url for p in test_cross}
    assert train_repos.isdisjoint(test_repos)
    assert audit["repo_overlap_after_filter"] == 0
    assert audit["overlapping_repos"] == ["repo/shared"]
    assert audit["kept_same_pairs"] + audit["dropped_same_pairs"] == audit["raw_same_pairs"]
    assert audit["kept_cross_pairs"] + audit["dropped_cross_pairs"] == audit["raw_cross_pairs"]
    assert len(train_same) > 0 and len(test_cross) > 0


def test_run_transfer_skips_missing_cooperbench(tmp_path):
    """run_transfer_evaluation writes transfer_same_to_cross.json and clean skipped CooperBench status."""
    pairs, trees, snap_map, _ = generate_synthetic_transfer_data(seed=7)
    same_res, cb_res = run_transfer_evaluation(
        pairs=pairs,
        repo_file_trees=trees,
        task_snapshot_map=snap_map,
        output_dir=tmp_path,
        cooperbench_path=tmp_path / "does_not_exist",
        download_cooperbench=False,
        n_splits=2,
        n_bootstrap=25,
        seed=7,
    )
    assert same_res["status"] == "completed"
    assert same_res["split_audit"]["repo_overlap_after_filter"] == 0
    assert "CollisionGuard (Cal.)" in same_res["metrics"]
    assert cb_res["status"] == "skipped"
    assert (tmp_path / "transfer_same_to_cross.json").exists()
    assert (tmp_path / "transfer_cooperbench.json").exists()


def test_plot_results_from_saved_artifacts_and_missing_graceful_skip(tmp_path):
    """plot_results.py skips empty outputs gracefully and generates all 4 PDF+PNG pairs from saved JSON/Parquet."""
    empty_out = tmp_path / "empty_outputs"
    empty_figs = tmp_path / "empty_figs"
    empty_out.mkdir(parents=True)
    skipped_status = generate_all_figures(empty_out, empty_figs)
    assert all(not ok for ok in skipped_status.values())

    out_dir = tmp_path / "outputs"
    fig_dir = tmp_path / "figures"
    out_dir.mkdir(parents=True)

    # 1. sim_sweep.json
    sweep = [
        {"tau": 0.0, "mean_delay_hours": 3.5, "conflict_avoidance_rate": 0.90},
        {"tau": 0.5, "mean_delay_hours": 1.2, "conflict_avoidance_rate": 0.72},
        {"tau": 1.0, "mean_delay_hours": 0.0, "conflict_avoidance_rate": 0.00},
    ]
    rnd_sweep = [
        {"tau": 0.0, "mean_delay_hours": 3.5, "conflict_avoidance_rate": 0.35},
        {"tau": 0.5, "mean_delay_hours": 1.2, "conflict_avoidance_rate": 0.22},
        {"tau": 1.0, "mean_delay_hours": 0.0, "conflict_avoidance_rate": 0.00},
    ]
    (out_dir / "sim_sweep.json").write_text(
        json.dumps(
            {
                "sweep": sweep,
                "random_baseline_sweep": rnd_sweep,
                "pareto_frontier": sweep,
                "operating_point_tau_0_50": {"queue_scheduler": sweep[1], "random_baseline": rnd_sweep[1]},
            }
        ),
        encoding="utf-8",
    )

    # 2. oof_predictions.parquet
    rng = np.random.default_rng(11)
    y = np.array([0, 1] * 20)
    prob_cal = np.clip(0.2 + 0.6 * y + rng.normal(0, 0.1, size=len(y)), 0.01, 0.99)
    pd.DataFrame(
        {
            "pair_id": [f"p_{i}" for i in range(len(y))],
            "split": ["oof"] * len(y),
            "label": y,
            "prob_raw": np.clip(prob_cal * 0.9, 0.01, 0.99),
            "prob_cal": prob_cal,
            "prob_bm25": np.clip(0.3 + 0.3 * y, 0.01, 0.99),
            "prob_logreg": np.clip(0.25 + 0.45 * y, 0.01, 0.99),
            "prob_single_stage": np.clip(0.4 + 0.15 * y, 0.01, 0.99),
        }
    ).to_parquet(out_dir / "oof_predictions.parquet", index=False)

    # 3. pipeline_results.json
    (out_dir / "pipeline_results.json").write_text(
        json.dumps(
            {
                "stage2_oof": {
                    "Base Rate": {
                        "pr_auc": {"point": 0.25, "ci_low": 0.20, "ci_high": 0.30},
                        "roc_auc": {"point": 0.50, "ci_low": 0.45, "ci_high": 0.55},
                    },
                    "BM25 Heuristic": {
                        "pr_auc": {"point": 0.52, "ci_low": 0.44, "ci_high": 0.60},
                        "roc_auc": {"point": 0.68, "ci_low": 0.60, "ci_high": 0.76},
                    },
                    "CollisionGuard (Cal.)": {
                        "pr_auc": {"point": 0.78, "ci_low": 0.70, "ci_high": 0.85},
                        "roc_auc": {"point": 0.86, "ci_low": 0.80, "ci_high": 0.92},
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    # 4. shap_by_taxonomy.json
    (out_dir / "shap_by_taxonomy.json").write_text(
        json.dumps(
            {
                "content": {"count": 18, "mean_abs_shap": {"f_expected_file_overlap": 0.42, "f_issue_sim": 0.19}},
                "modify_delete": {"count": 6, "mean_abs_shap": {"f_expected_file_overlap": 0.31, "f_issue_sim": 0.24}},
                "clean": {"count": 20, "mean_abs_shap": {"f_expected_file_overlap": 0.15, "f_issue_sim": 0.11}},
            }
        ),
        encoding="utf-8",
    )

    status = generate_all_figures(out_dir, fig_dir, dpi=100)
    assert all(status.values())
    for stem in status:
        pdf_p = fig_dir / f"{stem}.pdf"
        png_p = fig_dir / f"{stem}.png"
        assert pdf_p.exists() and pdf_p.stat().st_size > 0
        assert png_p.exists() and png_p.stat().st_size > 0
