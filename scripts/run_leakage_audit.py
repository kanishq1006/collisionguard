#!/usr/bin/env python3
"""CollisionGuard Feature Leakage Audit CLI Runner.

Executes honest pre-t0 OOF Stage 1 + Stage 2 inference versus post-execution
artifact contamination on real Parquet splits (or synthetic fallback), saving
the formal Delta Hit@K / PR-AUC / ROC-AUC audit table to outputs/leakage_audit.json.
"""

import argparse
import json
import logging
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from collisionguard.data.dataset import ConcurrentTaskPair, build_concurrent_pairs, load_pairs_from_parquet
from collisionguard.eval.leakage import LeakageAuditor
from run_pipeline import generate_synthetic_benchmark_tasks

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="CollisionGuard Feature Leakage Audit Runner")
    parser.add_argument("--input", type=str, default="data/splits/train_dev.parquet", help="Input Parquet pairs file")
    parser.add_argument("--snapshots-dir", type=str, default="data/interim/repo_snapshots", help="Pre-t0 repo snapshots directory")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save leakage_audit.json (default: outputs; outputs/synthetic with --synthetic)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random state seed")
    parser.add_argument("--top-k", type=int, default=50, help="Candidate retrieval top-k cutoff")
    parser.add_argument("--synthetic", action="store_true", help="Run on synthetic fallback benchmark")
    args = parser.parse_args()

    # Never fall back to synthetic data silently: that overwrote the committed outputs/leakage_audit.json.
    if not args.synthetic and not Path(args.input).exists():
        parser.error(
            f"--input {args.input} does not exist. Create the splits first (README step 2) "
            "or pass --synthetic for a smoke run."
        )
    if args.output_dir is None:
        args.output_dir = "outputs/synthetic" if args.synthetic else "outputs"

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.synthetic:
        pairs, repo_file_trees, snap_map, _ = load_pairs_from_parquet(args.input, snapshots_dir=args.snapshots_dir)
        tasks = list({t.task_id: t for p in pairs for t in (p.task_a, p.task_b)}.values())
        source_name = args.input
    else:
        tasks, repo_file_trees = generate_synthetic_benchmark_tasks()
        raw_pairs = build_concurrent_pairs(tasks, max_pairs_per_repo=20)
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
            for p in raw_pairs
        ]
        snap_map = {}
        source_name = "synthetic"

    auditor = LeakageAuditor(random_state=args.seed)
    retrieval_report = auditor.audit_retrieval_hit_rate(tasks, repo_file_trees, top_k=args.top_k)
    pipeline_report = auditor.audit_pipeline_leakage(
        pairs,
        repo_file_trees,
        snapshots_dir=args.snapshots_dir,
        task_snapshot_map=snap_map,
    )

    combined = {
        "source": source_name,
        "n_tasks": len(tasks),
        "n_pairs": len(pairs),
        "top_k": args.top_k,
        "retrieval_hit_rate": retrieval_report,
        "conflict_prediction": pipeline_report,
    }

    print("\n" + "=" * 76)
    print("COLLISIONGUARD FEATURE LEAKAGE AUDIT REPORT")
    print("=" * 76)
    print(f"Stage 1 Clean Hit@{args.top_k}:           {retrieval_report['clean_hit_at_k']:.4f}")
    print(f"Stage 1 Contaminated Hit@{args.top_k}:    {retrieval_report['contaminated_hit_at_k']:.4f}")
    print(f"Stage 1 Delta Hit@{args.top_k}:           {retrieval_report['hit_delta']:+.4f}")
    print(f"Stage 1 Clean Recall@{args.top_k}:        {retrieval_report['clean_recall_at_k']:.4f}")
    print(f"Stage 1 Contaminated Recall@{args.top_k}: {retrieval_report['contaminated_recall_at_k']:.4f}")
    print(f"Stage 1 Delta Recall@{args.top_k}:        {retrieval_report['recall_delta']:+.4f}")
    print("-" * 76)
    print(f"Stage 2 OOF Clean PR-AUC:      {pipeline_report['clean_pr_auc']:.4f}")
    print(f"Stage 2 Contaminated PR-AUC:   {pipeline_report['contaminated_pr_auc']:.4f}")
    print(f"Stage 2 Delta PR-AUC:          {pipeline_report['pr_auc_inflation_delta']:+.4f}")
    print(f"Stage 2 OOF Clean ROC-AUC:     {pipeline_report['clean_roc_auc']:.4f}")
    print(f"Stage 2 Contaminated ROC-AUC:  {pipeline_report['contaminated_roc_auc']:.4f}")
    print(f"Stage 2 Delta ROC-AUC:         {pipeline_report['roc_auc_inflation_delta']:+.4f}")
    print("=" * 76 + "\n")

    out_file = out_dir / "leakage_audit.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)
    logger.info("Saved leakage audit table to %s", out_file)


if __name__ == "__main__":
    main()
