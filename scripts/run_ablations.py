#!/usr/bin/env python3
"""CollisionGuard Ablation Suite CLI.

Evaluates:
1. Stage 1 path-masking ablation (explicit-path mention rate + metrics before & after masking).
2. Stage 1 retrieval source ablation (BM25-only vs Dense-only vs Hybrid vs Oracle).
3. Stage 2 ablations: overlap-only features, monotonic vs non-monotonic LightGBM, raw vs calibrated.

Saves structured summary to outputs/ablations.json.
"""

import argparse
from dataclasses import replace
import json
import logging
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from collisionguard.conflict.model import ConflictRiskClassifier
from collisionguard.data.dataset import ConcurrentTaskPair, TaskRecord, build_concurrent_pairs, load_pairs_from_parquet
from collisionguard.eval.metrics import compute_classification_metrics, compute_stage1_metrics
from collisionguard.eval.split import (
    RepositoryGroupKFold,
    fit_stage1_and_predict_footprints,
    generate_out_of_fold_footprints,
)
from collisionguard.localization.retrieval import HybridRetriever, load_sentence_transformer
from run_pipeline import (
    build_stage2_matrix,
    compute_issue_text_similarities,
    fit_nested_oof_calibrator,
    generate_synthetic_benchmark_tasks,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

EXPLICIT_PATH_RE = re.compile(
    r"(?:[A-Za-z0-9_.\-]+/)+[A-Za-z0-9_.\-]+|\b[A-Za-z0-9_\-]+\.(?:py|ts|tsx|js|jsx|go|rs|java|kt|c|cpp|h|hpp|php|rb|json|toml|yaml|yml|md|lock)\b"
)


def mask_explicit_paths(text: str) -> Tuple[str, bool]:
    """Regex-mask explicit file paths and source file names in issue descriptions."""
    if not text:
        return text, False
    masked, n_subs = EXPLICIT_PATH_RE.subn("<FILE_PATH>", text)
    return masked, n_subs > 0


def evaluate_stage1_and_stage2(
    pairs: List[ConcurrentTaskPair],
    repo_trees: Dict[str, List[str]],
    snap_map: Dict[str, str],
    snapshots_dir: str,
    encoder: Any,
    retrieval_mode: str = "hybrid",
    n_splits: int = 5,
    seed: int = 42,
    use_monotone: bool = True,
    overlap_only: bool = False,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    """Run OOF Stage 1 + Stage 2 evaluation returning Stage 1 metrics and Raw/Calibrated Stage 2 metrics."""
    n = len(pairs)
    y_all = np.array([int(p.label or 0) for p in pairs], dtype=int)
    text_sims = compute_issue_text_similarities(pairs, encoder, {})
    cv = RepositoryGroupKFold(n_splits=min(n_splits, len({p.repo_url for p in pairs})), shuffle=True, random_state=seed)

    oof_raw = np.zeros(n, dtype=float)
    oof_cal = np.zeros(n, dtype=float)
    ranked_lists: Dict[str, List[str]] = {}

    for fold_idx, (tr_idx, te_idx) in enumerate(cv.split(pairs), start=1):
        tr_pairs = [pairs[i] for i in tr_idx]
        te_pairs = [pairs[i] for i in te_idx]
        y_tr = y_all[tr_idx]

        tr_tasks = list({t.task_id: t for p in tr_pairs for t in (p.task_a, p.task_b)}.values())
        te_tasks = list({t.task_id: t for p in te_pairs for t in (p.task_a, p.task_b)}.values())

        tr_fp, _, tr_churn = generate_out_of_fold_footprints(
            tr_tasks,
            repo_trees,
            n_splits=min(n_splits, max(2, len({t.repo_url for t in tr_tasks}))),
            random_state=seed + fold_idx,
            snapshots_dir=snapshots_dir,
            task_snapshot_map=snap_map,
            encoder=encoder,
            retrieval_mode=retrieval_mode,
            return_details=True,
        )
        te_fp, te_ranked, te_churn = fit_stage1_and_predict_footprints(
            tr_tasks,
            te_tasks,
            repo_trees,
            snapshots_dir=snapshots_dir,
            task_snapshot_map=snap_map,
            encoder=encoder,
            retrieval_mode=retrieval_mode,
            random_state=seed + fold_idx,
        )
        ranked_lists.update(te_ranked)

        X_tr = build_stage2_matrix(tr_pairs, tr_fp, text_sims, tr_churn)
        X_te = build_stage2_matrix(te_pairs, te_fp, text_sims, te_churn)
        if overlap_only:
            # Zero out non-overlap contextual columns [5..8] preserving schema dimensionality
            X_tr[:, 5:] = 0.0
            X_te[:, 5:] = 0.0

        clf = ConflictRiskClassifier(
            n_estimators=100,
            random_state=seed,
            use_monotone_constraints=use_monotone,
        ).fit(X_tr, y_tr)
        raw_p = clf.predict_proba(X_te)
        oof_raw[te_idx] = raw_p

        cal = fit_nested_oof_calibrator(tr_pairs, X_tr, y_tr, random_state=seed + fold_idx, use_monotone=use_monotone)
        oof_cal[te_idx] = cal.calibrate(raw_p)

    all_tasks = {t.task_id: t for p in pairs for t in (p.task_a, p.task_b)}
    r_lists, g_truths = [], []
    for tid, t in all_tasks.items():
        if t.modified_files:
            r_lists.append(ranked_lists.get(tid, []))
            g_truths.append(t.modified_files)

    s1_metrics = compute_stage1_metrics(r_lists, g_truths)
    s2_metrics = {
        "raw": {k: round(v, 4) for k, v in compute_classification_metrics(y_all, oof_raw).items()},
        "calibrated": {k: round(v, 4) for k, v in compute_classification_metrics(y_all, oof_cal).items()},
    }
    return {k: round(v, 4) for k, v in s1_metrics.items()}, s2_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="CollisionGuard Stage 1 & Stage 2 Ablation Suite")
    parser.add_argument("--input", type=str, default="data/splits/train_dev.parquet", help="Input Parquet split")
    parser.add_argument("--snapshots-dir", type=str, default="data/interim/repo_snapshots", help="Pre-t0 repo snapshots dir")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for ablations.json (default: outputs; outputs/synthetic with --synthetic)",
    )
    parser.add_argument("--n-splits", type=int, default=5, help="RepositoryGroupKFold splits")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic fallback benchmark")
    args = parser.parse_args()

    # Never fall back to synthetic data silently: that overwrote the committed outputs/ablations.json.
    if not args.synthetic and not Path(args.input).exists():
        parser.error(
            f"--input {args.input} does not exist. Create the splits first (README step 2) "
            "or pass --synthetic for a smoke run."
        )
    if args.output_dir is None:
        args.output_dir = "outputs/synthetic" if args.synthetic else "outputs"

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    encoder = load_sentence_transformer("all-MiniLM-L6-v2")

    if not args.synthetic:
        pairs, repo_trees, snap_map, _ = load_pairs_from_parquet(args.input, snapshots_dir=args.snapshots_dir)
        source_name = args.input
    else:
        tasks_syn, repo_trees = generate_synthetic_benchmark_tasks()
        raw_syn = build_concurrent_pairs(tasks_syn, max_pairs_per_repo=20)
        pairs = [
            ConcurrentTaskPair(
                pair_id=p.pair_id,
                repo_url=p.repo_url,
                task_a=p.task_a,
                task_b=p.task_b,
                overlap_duration_hours=p.overlap_duration_hours,
                label=1 if bool(set(p.task_a.modified_files) & set(p.task_b.modified_files)) else 0,
                conflict_files=list(set(p.task_a.modified_files) & set(p.task_b.modified_files)),
            )
            for p in raw_syn
        ]
        snap_map = {}
        source_name = "synthetic"

    # 1. Path-Masking Ablation
    unique_tasks = {t.task_id: t for p in pairs for t in (p.task_a, p.task_b)}
    explicit_count = sum(
        1 for t in unique_tasks.values()
        if mask_explicit_paths(f"{t.issue_title} {t.issue_body}")[1]
    )
    explicit_rate = explicit_count / float(len(unique_tasks)) if unique_tasks else 0.0

    masked_pairs: List[ConcurrentTaskPair] = []
    for p in pairs:
        mt_a, _ = mask_explicit_paths(p.task_a.issue_title)
        mb_a, _ = mask_explicit_paths(p.task_a.issue_body)
        mt_b, _ = mask_explicit_paths(p.task_b.issue_title)
        mb_b, _ = mask_explicit_paths(p.task_b.issue_body)
        masked_pairs.append(
            replace(
                p,
                task_a=replace(p.task_a, issue_title=mt_a, issue_body=mb_a),
                task_b=replace(p.task_b, issue_title=mt_b, issue_body=mb_b),
            )
        )

    s1_unmasked, s2_unmasked = evaluate_stage1_and_stage2(
        pairs, repo_trees, snap_map, args.snapshots_dir, encoder, retrieval_mode="hybrid", n_splits=args.n_splits, seed=args.seed
    )
    s1_masked, s2_masked = evaluate_stage1_and_stage2(
        masked_pairs, repo_trees, snap_map, args.snapshots_dir, encoder, retrieval_mode="hybrid", n_splits=args.n_splits, seed=args.seed
    )

    # 2. Retrieval Source Ablation (BM25-only vs Dense-only vs Hybrid vs Oracle)
    s1_bm25, s2_bm25 = evaluate_stage1_and_stage2(
        pairs, repo_trees, snap_map, args.snapshots_dir, encoder, retrieval_mode="bm25", n_splits=args.n_splits, seed=args.seed
    )
    s1_dense, s2_dense = evaluate_stage1_and_stage2(
        pairs, repo_trees, snap_map, args.snapshots_dir, encoder, retrieval_mode="dense", n_splits=args.n_splits, seed=args.seed
    )

    # Oracle Stage 1 upper bound (ground-truth modified files)
    oracle_r = [t.modified_files for t in unique_tasks.values() if t.modified_files]
    s1_oracle = {k: round(v, 4) for k, v in compute_stage1_metrics(oracle_r, oracle_r).items()}

    # 3. Stage 2 Feature & Constraint Ablations
    _, s2_overlap_only = evaluate_stage1_and_stage2(
        pairs, repo_trees, snap_map, args.snapshots_dir, encoder, n_splits=args.n_splits, seed=args.seed, overlap_only=True
    )
    _, s2_non_monotonic = evaluate_stage1_and_stage2(
        pairs, repo_trees, snap_map, args.snapshots_dir, encoder, n_splits=args.n_splits, seed=args.seed, use_monotone=False
    )

    ablations = {
        "source": source_name,
        "n_pairs": len(pairs),
        "n_tasks": len(unique_tasks),
        "path_masking_ablation": {
            "explicit_path_rate": round(explicit_rate, 4),
            "unmasked": {"stage1": s1_unmasked, "stage2": s2_unmasked},
            "masked": {"stage1": s1_masked, "stage2": s2_masked},
        },
        "retrieval_source_ablation": {
            "bm25_only": {"stage1": s1_bm25, "stage2": s2_bm25},
            "dense_only": {"stage1": s1_dense, "stage2": s2_dense},
            "hybrid": {"stage1": s1_unmasked, "stage2": s2_unmasked},
            "oracle": {"stage1": s1_oracle},
        },
        "stage2_ablation": {
            "overlap_only": s2_overlap_only,
            "full_monotonic_raw_vs_cal": s2_unmasked,
            "non_monotonic": s2_non_monotonic,
        },
    }

    out_path = out_dir / "ablations.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(ablations, f, indent=2)
    logger.info("Saved ablation results to %s", out_path)


if __name__ == "__main__":
    main()
