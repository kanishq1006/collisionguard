#!/usr/bin/env python3
"""Train and export Stage 1 FootprintRanker and calibrated Stage 2 models for the offline demo.

Matches the exact `scripts/run_pipeline.py` training schedule on `data/splits/train_dev.parquet`,
verifies holdout metrics against `data/splits/holdout_test.parquet`, and writes a single bundle
to `data/interim/demo_models/collisionguard_demo_bundle.joblib`.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from collisionguard.conflict.calibration import (
    IsotonicProbabilityCalibrator,
    compute_expected_calibration_error,
)
from collisionguard.conflict.model import ConflictRiskClassifier
from collisionguard.conflict.overlap import (
    STAGE2_FEATURE_COLUMNS,
    compute_pairwise_overlap_features,
)
from collisionguard.data.dataset import ConcurrentTaskPair, TaskRecord, load_pairs_from_parquet
from collisionguard.eval.metrics import compute_stage1_metrics
from collisionguard.eval.split import (
    RepositoryGroupKFold,
    _build_stage1_rows,
    fit_stage1_and_predict_footprints,
    load_repo_snapshots_index,
)
from collisionguard.localization.cochange import CochangePatternMiner
from collisionguard.localization.ranker import (
    FEATURE_COLUMNS as STAGE1_FEATURE_COLUMNS,
    FootprintRanker,
)
from collisionguard.localization.retrieval import HybridRetriever, load_sentence_transformer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _compute_issue_text_similarities(
    pairs: List[ConcurrentTaskPair],
    encoder: Any,
    emb_cache: Dict[str, np.ndarray],
) -> Dict[str, float]:
    missing: List[TaskRecord] = []
    seen: set[str] = set()
    for p in pairs:
        for t in (p.task_a, p.task_b):
            if t.task_id not in emb_cache and t.task_id not in seen:
                seen.add(t.task_id)
                missing.append(t)

    if missing:
        texts = [f"{t.issue_title} {t.issue_body}".strip() or "empty issue" for t in missing]
        embs = encoder.encode(
            texts,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        for t, emb in zip(missing, embs):
            emb_cache[t.task_id] = emb

    return {
        p.pair_id: float(np.clip(np.dot(emb_cache[p.task_a.task_id], emb_cache[p.task_b.task_id]), -1.0, 1.0))
        for p in pairs
    }


def _build_stage2_matrix(
    pairs: List[ConcurrentTaskPair],
    footprints: Dict[str, Dict[str, float]],
    text_sims: Dict[str, float],
    churn_by_task: Dict[str, float],
) -> np.ndarray:
    rows = []
    for p in pairs:
        probs_a = footprints.get(p.task_a.task_id, {})
        probs_b = footprints.get(p.task_b.task_id, {})
        ag_a = getattr(p.task_a, "agent_id", None)
        ag_b = getattr(p.task_b, "agent_id", None)
        agent_hetero = bool(ag_a and ag_b and ag_a != ag_b)
        churn_14d = max(
            churn_by_task.get(p.task_a.task_id, 0.0),
            churn_by_task.get(p.task_b.task_id, 0.0),
        )
        feat = compute_pairwise_overlap_features(
            probs_a,
            probs_b,
            issue_text_similarity=text_sims.get(p.pair_id, 0.0),
            repo_churn_14d=churn_14d,
            agent_heterogeneity=agent_hetero,
            duration_overlap_hours=float(p.overlap_duration_hours),
        )
        rows.append(feat.to_array())
    return (
        np.asarray(rows, dtype=np.float32)
        if rows
        else np.empty((0, len(STAGE2_FEATURE_COLUMNS)), dtype=np.float32)
    )


def _fit_nested_oof_calibrator(
    train_pairs: List[ConcurrentTaskPair],
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
    n_inner_splits: int = 3,
) -> IsotonicProbabilityCalibrator:
    n_repos = len({p.repo_url for p in train_pairs})
    k = min(n_inner_splits, n_repos)
    oof_raw = np.zeros(len(train_pairs), dtype=float)

    if k >= 2:
        inner_cv = RepositoryGroupKFold(n_splits=k, shuffle=True, random_state=random_state)
        for in_tr, in_va in inner_cv.split(train_pairs):
            y_in_tr = y_train[in_tr]
            if len(np.unique(y_in_tr)) < 2:
                oof_raw[in_va] = float(np.mean(y_in_tr))
                continue
            clf = ConflictRiskClassifier(
                n_estimators=100,
                random_state=random_state,
                use_monotone_constraints=True,
            ).fit(X_train[in_tr], y_in_tr)
            oof_raw[in_va] = clf.predict_proba(X_train[in_va])
    else:
        oof_raw[:] = float(np.mean(y_train))

    return IsotonicProbabilityCalibrator().fit(oof_raw, y_train)


def export_bundle(
    train_dev_path: str = "data/splits/train_dev.parquet",
    holdout_path: str = "data/splits/holdout_test.parquet",
    snapshots_dir: str = "data/interim/repo_snapshots",
    output_path: str = "data/interim/demo_models/collisionguard_demo_bundle.joblib",
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train full Stage 1 + Stage 2 pipeline on train_dev and export joblib demo bundle."""
    encoder = load_sentence_transformer("all-MiniLM-L6-v2")
    emb_cache: Dict[str, np.ndarray] = {}

    train_pairs_all, repo_trees, snap_map, _ = load_pairs_from_parquet(
        train_dev_path, snapshots_dir=snapshots_dir
    )
    if not train_pairs_all:
        raise RuntimeError(f"No training pairs loaded from {train_dev_path}")

    n_pairs = len(train_pairs_all)
    y_all = np.array([int(p.label or 0) for p in train_pairs_all], dtype=int)
    repos_all = [p.repo_url for p in train_pairs_all]
    text_sims = _compute_issue_text_similarities(train_pairs_all, encoder, emb_cache)

    # 1. Build strictly out-of-fold Stage 2 matrix X_dev over train_dev (matching run_pipeline.py)
    oof_X_stage2 = np.zeros((n_pairs, len(STAGE2_FEATURE_COLUMNS)), dtype=np.float32)
    cv = RepositoryGroupKFold(
        n_splits=min(n_splits, len(set(repos_all))),
        shuffle=True,
        random_state=seed,
    )
    for fold_idx, (tr_idx, te_idx) in enumerate(cv.split(train_pairs_all), start=1):
        tr_pairs = [train_pairs_all[i] for i in tr_idx]
        te_pairs = [train_pairs_all[i] for i in te_idx]
        tr_tasks = list({t.task_id: t for p in tr_pairs for t in (p.task_a, p.task_b)}.values())
        te_tasks = list({t.task_id: t for p in te_pairs for t in (p.task_a, p.task_b)}.values())
        te_fp, _, te_churn = fit_stage1_and_predict_footprints(
            tr_tasks,
            te_tasks,
            repo_trees,
            snapshots_dir=snapshots_dir,
            task_snapshot_map=snap_map,
            encoder=encoder,
            random_state=seed + fold_idx,
        )
        oof_X_stage2[te_idx] = _build_stage2_matrix(te_pairs, te_fp, text_sims, te_churn)

    # 2. Fit production Stage 2 raw LightGBM + 3-fold nested OOF isotonic calibrator
    cg_final = ConflictRiskClassifier(
        n_estimators=100,
        random_state=seed,
        use_monotone_constraints=True,
    ).fit(oof_X_stage2, y_all)
    cal_final = _fit_nested_oof_calibrator(train_pairs_all, oof_X_stage2, y_all, random_state=seed)

    # 3. Fit production Stage 1 FootprintRanker on all train_dev unique tasks
    dev_unique_tasks = list({t.task_id: t for p in train_pairs_all for t in (p.task_a, p.task_b)}.values())
    snap_index = load_repo_snapshots_index(snapshots_dir)
    retriever_cache: Dict[str, HybridRetriever] = OrderedDict()
    miner_cache: Dict[str, CochangePatternMiner] = OrderedDict()

    tr_X, tr_y, tr_groups, _, _, _ = _build_stage1_rows(
        tasks=dev_unique_tasks,
        repo_file_trees=repo_trees,
        retriever_cache=retriever_cache,
        snapshot_index=snap_index,
        encoder=encoder,
        retrieval_mode="hybrid",
        task_snapshot_map=snap_map,
        miner_cache=miner_cache,
    )
    if not tr_X or not tr_groups:
        raise RuntimeError("Stage 1 feature extraction returned empty training rows.")
    stage1_ranker = FootprintRanker(n_estimators=50, random_state=seed).fit(
        np.array(tr_X), np.array(tr_y), tr_groups
    )

    # 4. Sanity-check bundle predictions on locked holdout_test.parquet
    sanity_check: Dict[str, Any] = {}
    if Path(holdout_path).exists():
        hold_pairs, hold_trees, hold_snap_map, _ = load_pairs_from_parquet(
            holdout_path, snapshots_dir=snapshots_dir
        )
        merged_trees = {**repo_trees, **hold_trees}
        merged_snap_map = {**snap_map, **hold_snap_map}
        hold_sims = _compute_issue_text_similarities(hold_pairs, encoder, emb_cache)
        hold_unique_tasks = list({t.task_id: t for p in hold_pairs for t in (p.task_a, p.task_b)}.values())

        te_X, _, _, cand_paths_by_task, slices_by_task, hold_churn = _build_stage1_rows(
            tasks=hold_unique_tasks,
            repo_file_trees=merged_trees,
            retriever_cache=retriever_cache,
            snapshot_index=snap_index,
            encoder=encoder,
            retrieval_mode="hybrid",
            task_snapshot_map=merged_snap_map,
            miner_cache=miner_cache,
        )
        all_probs = stage1_ranker.predict_probabilities(np.array(te_X))
        hold_fp: Dict[str, Dict[str, float]] = {}
        hold_ranked: Dict[str, List[str]] = {}
        for task in hold_unique_tasks:
            cands = cand_paths_by_task.get(task.task_id, [])
            sl_list = slices_by_task.get(task.task_id, [])
            if not cands or not sl_list:
                hold_fp[task.task_id] = {}
                hold_ranked[task.task_id] = []
                continue
            s_i, e_i = sl_list[0]
            probs = all_probs[s_i:e_i]
            hold_fp[task.task_id] = {cands[i]: float(probs[i]) for i in range(len(cands))}
            order = np.argsort(probs)[::-1]
            hold_ranked[task.task_id] = [cands[int(i)] for i in order]

        r_lists, g_truths = [], []
        for t in hold_unique_tasks:
            if t.modified_files:
                r_lists.append(hold_ranked.get(t.task_id, []))
                g_truths.append(t.modified_files)
        s1_metrics = compute_stage1_metrics(r_lists, g_truths)

        X_hold = _build_stage2_matrix(hold_pairs, hold_fp, hold_sims, hold_churn)
        y_hold = np.array([int(p.label or 0) for p in hold_pairs], dtype=int)
        raw_hold = cg_final.predict_proba(X_hold)
        cal_hold = cal_final.calibrate(raw_hold)
        ece_cal, _, _ = compute_expected_calibration_error(y_hold, cal_hold)

        sanity_check = {
            "n_pairs": len(hold_pairs),
            "stage1_hit_at_10": round(float(s1_metrics["hit_at_10"]), 4),
            "stage1_hit_at_50": round(float(s1_metrics["hit_at_50"]), 4),
            "raw_roc_auc": round(float(roc_auc_score(y_hold, raw_hold)), 4),
            "raw_pr_auc": round(float(average_precision_score(y_hold, raw_hold)), 4),
            "cal_roc_auc": round(float(roc_auc_score(y_hold, cal_hold)), 4),
            "cal_pr_auc": round(float(average_precision_score(y_hold, cal_hold)), 4),
            "cal_ece": round(float(ece_cal), 4),
        }

    bundle: Dict[str, Any] = {
        "stage1_ranker": stage1_ranker,
        "stage2_model": {
            "raw_classifier": cg_final,
            "calibrator": cal_final,
        },
        "feature_names": {
            "stage1": list(STAGE1_FEATURE_COLUMNS),
            "stage2": list(STAGE2_FEATURE_COLUMNS),
        },
        "metadata": {
            "train_split": train_dev_path,
            "holdout_split": holdout_path,
            "n_train_pairs": n_pairs,
            "n_train_repos": len(set(repos_all)),
            "n_train_tasks": len(dev_unique_tasks),
            "seed": seed,
            "exported_at_utc": datetime.now(timezone.utc).isoformat(),
            "holdout_sanity_check": sanity_check,
        },
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_file, compress=3)
    logger.info("Exported demo model bundle to %s (%.2f KB)", out_file, out_file.stat().st_size / 1024.0)
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained Stage 1 and Stage 2 demo bundle.")
    parser.add_argument("--train-dev", type=str, default="data/splits/train_dev.parquet")
    parser.add_argument("--holdout", type=str, default="data/splits/holdout_test.parquet")
    parser.add_argument("--snapshots-dir", type=str, default="data/interim/repo_snapshots")
    parser.add_argument(
        "--output",
        type=str,
        default="data/interim/demo_models/collisionguard_demo_bundle.joblib",
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    bundle = export_bundle(
        train_dev_path=args.train_dev,
        holdout_path=args.holdout,
        snapshots_dir=args.snapshots_dir,
        output_path=args.output,
        n_splits=args.n_splits,
        seed=args.seed,
    )
    t_load0 = time.perf_counter()
    _ = joblib.load(args.output)
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    print(json.dumps({
        "export_seconds": round(time.perf_counter() - t0, 2),
        "load_ms": round(load_ms, 2),
        "metadata": bundle["metadata"],
    }, indent=2))


if __name__ == "__main__":
    main()
