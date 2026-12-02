#!/usr/bin/env python3
"""
CollisionGuard — Same-to-Cross-Agent & CooperBench Transfer Evaluation.

Evaluates:
1. Same-Agent -> Cross-Agent generalization on AIDev pairs with strict
   zero-repository overlap between training (Same-Agent) and test (Cross-Agent)
   repositories, logging exact kept/dropped pair and repository counts.
2. Optional zero-shot Cross-Agent transfer onto CooperBench pairs
   (``--cooperbench-path`` / ``--download-cooperbench``), cleanly recording a
   skipped JSON status when local CooperBench data is absent.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

from collisionguard.conflict.model import ConflictRiskClassifier
from collisionguard.data.dataset import (
    ConcurrentTaskPair,
    TaskRecord,
    load_pairs_from_parquet,
)
from collisionguard.eval.baselines import (
    BM25OverlapBaseline,
    BaseRateBaseline,
    LogisticRegressionBaseline,
    SingleStageNoFootprintBaseline,
    TextSimilarityBaseline,
)
from collisionguard.eval.metrics import cluster_bootstrap_ci
from collisionguard.eval.split import (
    fit_stage1_and_predict_footprints,
    generate_out_of_fold_footprints,
)
from collisionguard.localization.retrieval import load_sentence_transformer

from run_pipeline import (
    build_stage2_matrix,
    compute_issue_text_similarities,
    fit_nested_oof_calibrator,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("run_transfer")


def is_cross_agent_pair(pair: ConcurrentTaskPair) -> bool:
    """Return True when the two tasks in a pair were authored by different agents."""
    ag_a = (pair.task_a.agent_id or "").strip().lower()
    ag_b = (pair.task_b.agent_id or "").strip().lower()
    if ag_a and ag_b:
        return ag_a != ag_b
    return False


def partition_same_to_cross_zero_overlap(
    pairs: Sequence[ConcurrentTaskPair],
) -> Tuple[List[ConcurrentTaskPair], List[ConcurrentTaskPair], Dict[str, Any]]:
    """Split pairs into Same-Agent train and Cross-Agent test with zero repo overlap.

    Returns (train_same, test_cross, audit_stats). Always guarantees
    ``{p.repo_url for p in train_same}.isdisjoint({p.repo_url for p in test_cross})``.
    """
    raw_same = [p for p in pairs if not is_cross_agent_pair(p)]
    raw_cross = [p for p in pairs if is_cross_agent_pair(p)]

    same_repos = {p.repo_url for p in raw_same}
    cross_repos = {p.repo_url for p in raw_cross}
    overlap_repos = sorted(same_repos & cross_repos)

    if not overlap_repos:
        train_same, test_cross = raw_same, raw_cross
        strategy = "naturally_disjoint"
    else:
        overlap_set = set(overlap_repos)
        # Candidate A: drop overlapping repos from same_agent train (keeps scarce cross-agent test intact)
        train_a = [p for p in raw_same if p.repo_url not in overlap_set]
        test_a = list(raw_cross)
        # Candidate B: drop overlapping repos from cross_agent test
        train_b = list(raw_same)
        test_b = [p for p in raw_cross if p.repo_url not in overlap_set]

        if len({p.repo_url for p in train_a}) >= 2 and len(train_a) >= 5 and len(test_a) >= 1:
            train_same, test_cross = train_a, test_a
            strategy = "dropped_overlap_from_same_train"
        elif len(test_b) >= 1 and len(train_b) >= 1:
            train_same, test_cross = train_b, test_b
            strategy = "dropped_overlap_from_cross_test"
        else:
            # Partition overlapping repos deterministically so both splits retain distinct repos.
            same_only_repos = same_repos - overlap_set
            cross_only_repos = cross_repos - overlap_set
            assign_train: set[str] = set(same_only_repos)
            assign_test: set[str] = set(cross_only_repos)
            for idx, repo in enumerate(overlap_repos):
                if len(assign_train) <= len(assign_test) and idx % 2 == 0:
                    assign_train.add(repo)
                elif len(assign_test) == 0:
                    assign_test.add(repo)
                elif len(assign_train) == 0:
                    assign_train.add(repo)
                elif idx % 2 == 0:
                    assign_train.add(repo)
                else:
                    assign_test.add(repo)
            train_same = [p for p in raw_same if p.repo_url in assign_train]
            test_cross = [p for p in raw_cross if p.repo_url in assign_test]
            strategy = "partitioned_overlapping_repos"

    train_repos = {p.repo_url for p in train_same}
    test_repos = {p.repo_url for p in test_cross}
    if not train_repos.isdisjoint(test_repos):
        raise AssertionError("Zero-repository-overlap invariant violated in Same->Cross split.")

    stats = {
        "strategy": strategy,
        "raw_same_pairs": len(raw_same),
        "raw_cross_pairs": len(raw_cross),
        "raw_same_repos": len(same_repos),
        "raw_cross_repos": len(cross_repos),
        "overlapping_repos_count": len(overlap_repos),
        "overlapping_repos": overlap_repos,
        "kept_same_pairs": len(train_same),
        "dropped_same_pairs": len(raw_same) - len(train_same),
        "kept_cross_pairs": len(test_cross),
        "dropped_cross_pairs": len(raw_cross) - len(test_cross),
        "train_repos": len(train_repos),
        "test_repos": len(test_repos),
        "repo_overlap_after_filter": len(train_repos & test_repos),
    }
    return train_same, test_cross, stats


def _unique_tasks_and_trees(
    pairs: Sequence[ConcurrentTaskPair],
    repo_file_trees: Dict[str, List[str]],
) -> Tuple[List[TaskRecord], Dict[str, List[str]]]:
    """Deduplicate tasks from pairs and fall back to observed modified files for missing trees."""
    by_id: Dict[str, TaskRecord] = {}
    trees = {k: list(v) for k, v in repo_file_trees.items()}
    for p in pairs:
        for t in (p.task_a, p.task_b):
            by_id.setdefault(t.task_id, t)
            if t.modified_files:
                existing = set(trees.get(p.repo_url, []))
                existing.update(t.modified_files)
                trees[p.repo_url] = sorted(existing)
    return list(by_id.values()), trees


def _evaluate_model_map(
    y_true: np.ndarray,
    repo_urls: List[str],
    model_probs: Dict[str, np.ndarray],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute cluster-bootstrap CIs across all metrics for every evaluated model."""
    metric_keys = ["roc_auc", "pr_auc", "ece", "brier_score", "recall_at_p50"]
    out: Dict[str, Any] = {}
    for name, probs in model_probs.items():
        if len(np.unique(y_true)) < 2:
            out[name] = {
                "status": "single_class_target",
                "mean_prob": float(np.mean(probs)) if len(probs) else 0.0,
                "conflict_rate": float(np.mean(y_true)) if len(y_true) else 0.0,
            }
            continue
        cis = cluster_bootstrap_ci(
            y_true=y_true,
            y_prob=probs,
            repo_urls=repo_urls,
            metric_keys=metric_keys,
            n_resamples=n_bootstrap,
            random_state=seed,
        )
        normalized: Dict[str, Dict[str, float]] = {}
        for m, entry in cis.items():
            if isinstance(entry, dict):
                normalized[m] = {
                    "point": float(entry["point"]),
                    "ci_low": float(entry["ci_low"]),
                    "ci_high": float(entry["ci_high"]),
                }
            else:
                pt, lo, hi = entry
                normalized[m] = {"point": float(pt), "ci_low": float(lo), "ci_high": float(hi)}
        out[name] = normalized
    return out


def _fit_and_predict_transfer(
    train_pairs: List[ConcurrentTaskPair],
    test_pairs: List[ConcurrentTaskPair],
    repo_file_trees: Dict[str, List[str]],
    task_snapshot_map: Dict[str, str],
    snapshots_dir: Optional[str | Path] = None,
    seed: int = 42,
    n_splits: int = 5,
    n_bootstrap: int = 1000,
) -> Tuple[Dict[str, Any], ConflictRiskClassifier, Any, List[TaskRecord], Dict[str, List[str]]]:
    """Fit Stage 1 + Stage 2 + baselines on train_pairs and evaluate zero-shot on test_pairs."""
    train_tasks, merged_trees = _unique_tasks_and_trees(train_pairs, repo_file_trees)
    test_tasks, merged_trees = _unique_tasks_and_trees(test_pairs, merged_trees)

    encoder = load_sentence_transformer()
    emb_cache: Dict[str, np.ndarray] = {}

    n_train_repos = len({t.repo_url for t in train_tasks})
    train_fp, _, train_churn = generate_out_of_fold_footprints(
        train_tasks,
        merged_trees,
        n_splits=min(n_splits, max(2, n_train_repos)) if n_train_repos >= 2 else 1,
        random_state=seed,
        snapshots_dir=snapshots_dir,
        task_snapshot_map=task_snapshot_map,
        encoder=encoder,
        return_details=True,
    )
    test_fp, _, test_churn = fit_stage1_and_predict_footprints(
        train_tasks,
        test_tasks,
        merged_trees,
        snapshots_dir=snapshots_dir,
        task_snapshot_map=task_snapshot_map,
        encoder=encoder,
        random_state=seed,
    )

    train_sims = compute_issue_text_similarities(train_pairs, encoder, emb_cache)
    test_sims = compute_issue_text_similarities(test_pairs, encoder, emb_cache)

    X_train = build_stage2_matrix(train_pairs, train_fp, train_sims, train_churn)
    X_test = build_stage2_matrix(test_pairs, test_fp, test_sims, test_churn)
    y_train = np.array([1 if p.label == 1 else 0 for p in train_pairs], dtype=int)
    y_test = np.array([1 if p.label == 1 else 0 for p in test_pairs], dtype=int)
    repos_test = [p.repo_url for p in test_pairs]

    preds: Dict[str, np.ndarray] = {}
    preds["Base Rate"] = BaseRateBaseline().fit(train_pairs, y_train).predict_proba(test_pairs)
    preds["Text Cosine"] = TextSimilarityBaseline().fit(train_pairs, y_train).predict_proba(test_pairs)
    preds["BM25 Heuristic"] = BM25OverlapBaseline(repo_file_trees=merged_trees).fit(train_pairs, y_train).predict_proba(test_pairs)
    preds["Logistic Regression"] = (
        LogisticRegressionBaseline(random_state=seed)
        .fit(train_pairs, y_train, X=X_train)
        .predict_proba(test_pairs, X=X_test)
    )

    ss_churn = {p.pair_id: max(train_churn.get(p.task_a.task_id, 0.0), train_churn.get(p.task_b.task_id, 0.0)) for p in train_pairs}
    ss_churn.update({p.pair_id: max(test_churn.get(p.task_a.task_id, 0.0), test_churn.get(p.task_b.task_id, 0.0)) for p in test_pairs})
    preds["Single-Stage No-Footprint"] = (
        SingleStageNoFootprintBaseline(repo_churn_map=ss_churn, random_state=seed)
        .fit(train_pairs, y_train)
        .predict_proba(test_pairs)
    )

    cg_model = ConflictRiskClassifier(n_estimators=100, random_state=seed).fit(X_train, y_train)
    raw_test = cg_model.predict_proba(X_test)
    preds["CollisionGuard (Raw)"] = raw_test

    calibrator = fit_nested_oof_calibrator(train_pairs, X_train, y_train, random_state=seed)
    preds["CollisionGuard (Cal.)"] = calibrator.calibrate(raw_test)

    eval_summary = _evaluate_model_map(
        y_true=y_test,
        repo_urls=repos_test,
        model_probs=preds,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    return eval_summary, cg_model, calibrator, train_tasks, merged_trees


def generate_synthetic_transfer_data(
    seed: int = 42,
) -> Tuple[List[ConcurrentTaskPair], Dict[str, List[str]], Dict[str, str], List[ConcurrentTaskPair]]:
    """Build deterministic synthetic multi-repo AIDev + CooperBench pairs for smoke tests."""
    rng = np.random.default_rng(seed)
    file_sets = {
        "auth": ["src/auth/login.py", "src/auth/tokens.py", "tests/test_auth.py", "src/utils.py"],
        "api": ["src/api/routes.py", "src/api/schemas.py", "tests/test_api.py", "pyproject.toml"],
        "db": ["src/db/models.py", "src/db/migrations.py", "tests/test_db.py", "README.md"],
        "cli": ["src/cli/main.py", "src/cli/config.py", "tests/test_cli.py", "setup.cfg"],
    }

    def make_repo_pairs(
        repo_url: str,
        n_pairs: int,
        cross_agent: bool,
        prefix: str,
        include_overlap_agent: bool = False,
    ) -> Tuple[List[ConcurrentTaskPair], Dict[str, List[str]]]:
        domain_keys = list(file_sets.keys())
        all_files = sorted({f for fl in file_sets.values() for f in fl})
        trees = {repo_url: all_files}
        out_pairs: List[ConcurrentTaskPair] = []
        for idx in range(n_pairs):
            dom_a = domain_keys[idx % len(domain_keys)]
            conflict = bool(idx % 3 == 0)
            dom_b = dom_a if conflict else domain_keys[(idx + 1) % len(domain_keys)]
            f_a = [file_sets[dom_a][0], file_sets[dom_a][2]]
            f_b = [file_sets[dom_b][0], file_sets[dom_b][1]] if conflict else [file_sets[dom_b][1], file_sets[dom_b][2]]

            if cross_agent and not include_overlap_agent:
                ag_a, ag_b = "codex", "claude_code"
            elif cross_agent and include_overlap_agent:
                ag_a, ag_b = ("codex", "codex") if idx == 0 else ("codex", "devin")
            else:
                ag_a, ag_b = "copilot", "copilot"

            base_open = pd.Timestamp("2025-02-02T10:00:00Z") + pd.Timedelta(hours=idx)
            t_a = TaskRecord(
                task_id=f"{prefix}_a_{idx}",
                repo_url=repo_url,
                head_sha=f"sha_{prefix}_a_{idx}",
                issue_id=f"iss_{prefix}_a_{idx}",
                issue_title=f"Fix {dom_a} bug in {f_a[0]}",
                issue_body=f"Update validation and tests inside {f_a[0]}",
                issue_created_at=base_open - pd.Timedelta(hours=2),
                pr_created_at=base_open,
                pr_closed_at=base_open + pd.Timedelta(hours=4),
                modified_files=f_a,
                agent_id=ag_a,
            )
            t_b = TaskRecord(
                task_id=f"{prefix}_b_{idx}",
                repo_url=repo_url,
                head_sha=f"sha_{prefix}_b_{idx}",
                issue_id=f"iss_{prefix}_b_{idx}",
                issue_title=f"Refactor {dom_b} handler",
                issue_body=f"Modify {f_b[0]} handler logic and adjust tests",
                issue_created_at=base_open - pd.Timedelta(hours=1),
                pr_created_at=base_open + pd.Timedelta(hours=1),
                pr_closed_at=base_open + pd.Timedelta(hours=5),
                modified_files=f_b,
                agent_id=ag_b,
            )
            out_pairs.append(
                ConcurrentTaskPair(
                    pair_id=f"{prefix}_pair_{idx}",
                    repo_url=repo_url,
                    task_a=t_a,
                    task_b=t_b,
                    overlap_duration_hours=3.0,
                    label=1 if conflict else 0,
                    conflict_files=[f_a[0]] if conflict else [],
                )
            )
        return out_pairs, trees

    all_pairs: List[ConcurrentTaskPair] = []
    all_trees: Dict[str, List[str]] = {}
    for r_i in range(4):
        ps, ts = make_repo_pairs(f"https://github.com/syn/same-repo-{r_i}", 10, cross_agent=False, prefix=f"sr{r_i}")
        all_pairs.extend(ps)
        all_trees.update(ts)
    for r_i in range(3):
        ps, ts = make_repo_pairs(
            f"https://github.com/syn/cross-repo-{r_i}",
            10,
            cross_agent=True,
            prefix=f"cr{r_i}",
            include_overlap_agent=(r_i == 0),
        )
        all_pairs.extend(ps)
        all_trees.update(ts)

    cooper_pairs: List[ConcurrentTaskPair] = []
    for r_i in range(2):
        ps, ts = make_repo_pairs(f"https://github.com/cooperbench/repo-{r_i}", 8, cross_agent=True, prefix=f"cb{r_i}")
        cooper_pairs.extend(ps)
        all_trees.update(ts)

    rng.random()
    return all_pairs, all_trees, {}, cooper_pairs


def _load_cooperbench_pairs(
    cooperbench_path: Optional[str | Path],
    download_cooperbench: bool = False,
) -> Tuple[Optional[List[ConcurrentTaskPair]], Dict[str, List[str]], Dict[str, str], str]:
    """Load local CooperBench pairs if available, or return (None, ..., reason) cleanly."""
    if cooperbench_path is None:
        if not download_cooperbench:
            return None, {}, {}, "CooperBench path not provided and --download-cooperbench not set."
        try:
            from huggingface_hub import snapshot_download

            dl_dir = snapshot_download(repo_id="CodeConflict/cooperbench", repo_type="dataset")
            cooperbench_path = Path(dl_dir)
        except Exception as exc:
            return None, {}, {}, f"CooperBench download unavailable: {exc}"

    cb_path = Path(cooperbench_path)
    if not cb_path.exists():
        return None, {}, {}, f"CooperBench path does not exist: {cb_path}"

    parquet_candidates = [cb_path] if cb_path.is_file() and cb_path.suffix == ".parquet" else sorted(cb_path.rglob("*.parquet"))
    if parquet_candidates:
        try:
            pairs, trees, snap_map, _ = load_pairs_from_parquet(parquet_candidates[0], only_valid_t0=False)
            return pairs, trees, snap_map, f"Loaded {len(pairs)} pairs from {parquet_candidates[0]}"
        except Exception as exc:
            return None, {}, {}, f"Failed parsing CooperBench parquet {parquet_candidates[0]}: {exc}"

    return None, {}, {}, f"No supported Parquet dataset found under {cb_path}"


def run_transfer_evaluation(
    pairs: List[ConcurrentTaskPair],
    repo_file_trees: Dict[str, List[str]],
    task_snapshot_map: Dict[str, str],
    snapshots_dir: Optional[str | Path] = None,
    output_dir: str | Path = "outputs",
    cooperbench_path: Optional[str | Path] = None,
    download_cooperbench: bool = False,
    synthetic_cooperbench_pairs: Optional[List[ConcurrentTaskPair]] = None,
    n_splits: int = 5,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run Same->Cross-Agent transfer and optional CooperBench transfer, saving JSON artifacts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_same, test_cross, split_audit = partition_same_to_cross_zero_overlap(pairs)
    logger.info(
        "Same->Cross zero-overlap split (%s): train=%d (%d repos, dropped %d), test=%d (%d repos, dropped %d)",
        split_audit["strategy"],
        split_audit["kept_same_pairs"],
        split_audit["train_repos"],
        split_audit["dropped_same_pairs"],
        split_audit["kept_cross_pairs"],
        split_audit["test_repos"],
        split_audit["dropped_cross_pairs"],
    )

    same_to_cross_payload: Dict[str, Any] = {
        "split_audit": split_audit,
        "train_conflict_rate": float(np.mean([1 if p.label == 1 else 0 for p in train_same])) if train_same else 0.0,
        "test_conflict_rate": float(np.mean([1 if p.label == 1 else 0 for p in test_cross])) if test_cross else 0.0,
    }

    trained_state: Optional[Tuple[ConflictRiskClassifier, Any, List[TaskRecord], Dict[str, List[str]]]] = None
    if train_same and test_cross:
        metrics_by_model, cg_model, calibrator, train_tasks, merged_trees = _fit_and_predict_transfer(
            train_pairs=train_same,
            test_pairs=test_cross,
            repo_file_trees=repo_file_trees,
            task_snapshot_map=task_snapshot_map,
            snapshots_dir=snapshots_dir,
            seed=seed,
            n_splits=n_splits,
            n_bootstrap=n_bootstrap,
        )
        same_to_cross_payload["status"] = "completed"
        same_to_cross_payload["metrics"] = metrics_by_model
        trained_state = (cg_model, calibrator, train_tasks, merged_trees)
    else:
        same_to_cross_payload["status"] = "skipped"
        same_to_cross_payload["reason"] = "Insufficient non-overlapping Same-Agent train or Cross-Agent test pairs."
        same_to_cross_payload["metrics"] = {}

    same_cross_path = out_dir / "transfer_same_to_cross.json"
    with open(same_cross_path, "w", encoding="utf-8") as f:
        json.dump(same_to_cross_payload, f, indent=2)
    logger.info("Saved Same->Cross transfer results -> %s", same_cross_path)

    # Optional CooperBench transfer
    cb_pairs: Optional[List[ConcurrentTaskPair]] = None
    cb_trees: Dict[str, List[str]] = {}
    cb_snap_map: Dict[str, str] = {}
    cb_reason = ""
    if synthetic_cooperbench_pairs is not None:
        cb_pairs = list(synthetic_cooperbench_pairs)
        _, cb_trees = _unique_tasks_and_trees(cb_pairs, repo_file_trees)
        cb_reason = "Synthetic CooperBench smoke workload"
    else:
        cb_pairs, cb_trees, cb_snap_map, cb_reason = _load_cooperbench_pairs(
            cooperbench_path=cooperbench_path,
            download_cooperbench=download_cooperbench,
        )

    cooper_payload: Dict[str, Any] = {
        "source": str(cooperbench_path) if cooperbench_path else ("synthetic" if cb_pairs is not None else None),
        "notes": cb_reason,
    }
    if cb_pairs and trained_state is not None:
        cg_model, calibrator, train_tasks, merged_trees = trained_state
        for k, v in cb_trees.items():
            merged_trees.setdefault(k, v)
        cb_tasks, merged_trees = _unique_tasks_and_trees(cb_pairs, merged_trees)
        encoder = load_sentence_transformer()
        emb_cache: Dict[str, np.ndarray] = {}
        cb_fp, _, cb_churn = fit_stage1_and_predict_footprints(
            train_tasks,
            cb_tasks,
            merged_trees,
            snapshots_dir=snapshots_dir,
            task_snapshot_map={**task_snapshot_map, **cb_snap_map},
            encoder=encoder,
            random_state=seed,
        )
        cb_sims = compute_issue_text_similarities(cb_pairs, encoder, emb_cache)
        X_cb = build_stage2_matrix(cb_pairs, cb_fp, cb_sims, cb_churn)
        y_cb = np.array([1 if p.label == 1 else 0 for p in cb_pairs], dtype=int)
        raw_cb = cg_model.predict_proba(X_cb)
        cal_cb = calibrator.calibrate(raw_cb)
        cooper_payload["status"] = "completed"
        cooper_payload["n_pairs"] = len(cb_pairs)
        cooper_payload["n_repos"] = len({p.repo_url for p in cb_pairs})
        cooper_payload["conflict_rate"] = float(np.mean(y_cb)) if len(y_cb) else 0.0
        cooper_payload["metrics"] = _evaluate_model_map(
            y_true=y_cb,
            repo_urls=[p.repo_url for p in cb_pairs],
            model_probs={
                "CollisionGuard (Raw)": raw_cb,
                "CollisionGuard (Cal.)": cal_cb,
            },
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    else:
        cooper_payload["status"] = "skipped"
        cooper_payload["n_pairs"] = 0
        cooper_payload["metrics"] = {}

    cooper_path = out_dir / "transfer_cooperbench.json"
    with open(cooper_path, "w", encoding="utf-8") as f:
        json.dump(cooper_payload, f, indent=2)
    logger.info("Saved CooperBench transfer artifact (%s) -> %s", cooper_payload["status"], cooper_path)

    return same_to_cross_payload, cooper_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CollisionGuard Same-to-Cross-Agent and CooperBench Transfer Runner"
    )
    parser.add_argument(
        "--train-pairs",
        type=str,
        default="data/splits/train_dev.parquet",
        help="Path to labeled pairs Parquet (default: data/splits/train_dev.parquet)",
    )
    parser.add_argument(
        "--extra-pairs",
        type=str,
        default="data/splits/holdout_test.parquet",
        help="Optional second pairs Parquet to combine before agent-split partitioning",
    )
    parser.add_argument(
        "--snapshots-dir",
        type=str,
        default="data/interim/repo_snapshots",
        help="Optional directory of cached pre-t0 repository trees",
    )
    parser.add_argument(
        "--cooperbench-path",
        type=str,
        default=None,
        help="Optional path to local CooperBench Parquet/dataset directory",
    )
    parser.add_argument(
        "--download-cooperbench",
        action="store_true",
        help="Attempt to download CooperBench dataset from HuggingFace if local path is omitted",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save transfer JSON files (default: outputs; outputs/synthetic with --synthetic)",
    )
    parser.add_argument("--n-splits", type=int, default=5, help="OOF CV splits inside Same-Agent train")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Cluster-bootstrap resamples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--synthetic", action="store_true", help="Run smoke evaluation on synthetic multi-agent pairs")
    args = parser.parse_args()

    if not args.synthetic and not Path(args.train_pairs).exists():
        parser.error(
            f"--train-pairs {args.train_pairs} does not exist. Create the splits first (README step 2) "
            "or pass --synthetic for a smoke run."
        )
    if args.output_dir is None:
        # Synthetic smoke runs must not overwrite the committed outputs/transfer_*.json.
        args.output_dir = "outputs/synthetic" if args.synthetic else "outputs"

    if args.synthetic:
        pairs, trees, snap_map, cb_pairs = generate_synthetic_transfer_data(seed=args.seed)
        run_transfer_evaluation(
            pairs=pairs,
            repo_file_trees=trees,
            task_snapshot_map=snap_map,
            snapshots_dir=None,
            output_dir=args.output_dir,
            synthetic_cooperbench_pairs=cb_pairs,
            n_splits=min(3, args.n_splits),
            n_bootstrap=min(200, args.n_bootstrap),
            seed=args.seed,
        )
        return

    snapshots_dir = Path(args.snapshots_dir) if args.snapshots_dir and Path(args.snapshots_dir).exists() else None
    pairs, trees, snap_map, _ = load_pairs_from_parquet(
        args.train_pairs, snapshots_dir=snapshots_dir, only_valid_t0=True
    )
    if args.extra_pairs and Path(args.extra_pairs).exists():
        extra_pairs, extra_trees, extra_snap, _ = load_pairs_from_parquet(
            args.extra_pairs, snapshots_dir=snapshots_dir, only_valid_t0=True
        )
        seen_ids = {p.pair_id for p in pairs}
        for p in extra_pairs:
            if p.pair_id not in seen_ids:
                pairs.append(p)
                seen_ids.add(p.pair_id)
        for repo, fl in extra_trees.items():
            trees.setdefault(repo, fl)
        snap_map.update(extra_snap)

    run_transfer_evaluation(
        pairs=pairs,
        repo_file_trees=trees,
        task_snapshot_map=snap_map,
        snapshots_dir=snapshots_dir,
        output_dir=args.output_dir,
        cooperbench_path=args.cooperbench_path,
        download_cooperbench=args.download_cooperbench,
        n_splits=args.n_splits,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
