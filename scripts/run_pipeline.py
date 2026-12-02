#!/usr/bin/env python3
"""CollisionGuard Unified Real-Data OOF End-to-End Evaluation Pipeline CLI.

Runs strict out-of-fold Stage 1 FootprintRanker, Stage 2 Monotonic LightGBM,
and nested OOF Isotonic Calibration across 5-fold RepositoryGroupKFold on
`train_dev`, evaluates all 9 models/baselines with repository-cluster bootstrap
95% CIs and paired significance tests vs BM25 Heuristic, computes taxonomy-grouped
TreeSHAP attributions, and optionally evaluates the locked `holdout` split.

Outputs:
  - outputs/pipeline_results.json
  - outputs/oof_predictions.parquet
  - outputs/shap_by_taxonomy.json
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from collisionguard.conflict.calibration import IsotonicProbabilityCalibrator
from collisionguard.conflict.model import ConflictRiskClassifier
from collisionguard.conflict.overlap import STAGE2_FEATURE_COLUMNS, compute_pairwise_overlap_features
from collisionguard.data.dataset import ConcurrentTaskPair, TaskRecord, build_concurrent_pairs, load_pairs_from_parquet
from collisionguard.eval.baselines import (
    BaseRateBaseline,
    BM25OverlapBaseline,
    LogisticRegressionBaseline,
    OwhadiKareshkPostExecBaseline,
    SingleStageNoFootprintBaseline,
    TextSimilarityBaseline,
    TrueFileFootprintOracle,
)
from collisionguard.eval.interpretability import ConflictRiskExplainer
from collisionguard.eval.metrics import (
    cluster_bootstrap_ci,
    compute_stage1_metrics,
    paired_cluster_bootstrap_test,
)
from collisionguard.eval.split import (
    RepositoryGroupKFold,
    fit_stage1_and_predict_footprints,
    generate_out_of_fold_footprints,
)
from collisionguard.localization.retrieval import load_sentence_transformer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def generate_synthetic_benchmark_tasks() -> Tuple[List[TaskRecord], Dict[str, List[str]]]:
    """Generate deterministic multi-repository synthetic benchmark tasks for fallback smoke runs."""
    repos = ["https://github.com/org/repo-alpha", "https://github.com/org/repo-beta", "https://github.com/org/repo-gamma", "https://github.com/org/repo-delta", "https://github.com/org/repo-epsilon"]
    repo_file_trees = {
        repos[0]: ["src/auth.py", "src/models.py", "src/views.py", "package.json", "README.md"],
        repos[1]: ["src/server.go", "src/db.go", "go.mod", "Makefile", "docs/index.md"],
        repos[2]: ["src/core.rs", "src/lib.rs", "Cargo.toml", "tests/unit.rs", "benches/bench.rs"],
        repos[3]: ["src/api.py", "src/cache.py", "requirements.txt", "tests/test_api.py", "README.md"],
        repos[4]: ["src/index.ts", "src/router.ts", "package.json", "tsconfig.json", "tests/router.test.ts"],
    }

    tasks: List[TaskRecord] = []
    base_time = pd.Timestamp("2025-01-01 08:00:00", tz="UTC")
    agents = ["OpenAI_Codex", "Devin", "Cursor"]

    for repo_idx, repo in enumerate(repos):
        files = repo_file_trees[repo]
        for t_idx in range(8):
            task_id = f"task_{repo_idx}_{t_idx}"
            open_t = base_time + pd.Timedelta(hours=t_idx * 2)
            close_t = open_t + pd.Timedelta(hours=3 + (t_idx % 4))
            create_t = open_t - pd.Timedelta(hours=1)
            mod_file = files[t_idx % len(files)]
            tasks.append(
                TaskRecord(
                    task_id=task_id,
                    repo_url=repo,
                    head_sha=f"sha_{repo_idx}_{t_idx}",
                    issue_id=f"issue_{repo_idx}_{t_idx}",
                    issue_title=f"Refactor module {mod_file.split('/')[-1]} feature {t_idx}",
                    issue_body=f"Implementation updates to handle concurrency in {mod_file} for task {task_id}",
                    issue_created_at=create_t,
                    pr_created_at=open_t,
                    pr_closed_at=close_t,
                    modified_files=[mod_file],
                    agent_id=agents[t_idx % len(agents)],
                )
            )
    return tasks, repo_file_trees


def compute_issue_text_similarities(
    pairs: List[ConcurrentTaskPair],
    encoder: Any,
    emb_cache: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Compute pairwise cosine similarity between L2-normalized MiniLM embeddings of task A and B."""
    missing: List[TaskRecord] = []
    seen: set[str] = set()
    for p in pairs:
        for t in (p.task_a, p.task_b):
            if t.task_id not in emb_cache and t.task_id not in seen:
                seen.add(t.task_id)
                missing.append(t)

    if missing:
        texts = [f"{t.issue_title} {t.issue_body}".strip() or "empty issue" for t in missing]
        embs = encoder.encode(texts, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
        for t, emb in zip(missing, embs):
            emb_cache[t.task_id] = emb

    sims: Dict[str, float] = {}
    for p in pairs:
        ea = emb_cache[p.task_a.task_id]
        eb = emb_cache[p.task_b.task_id]
        sims[p.pair_id] = float(np.clip(np.dot(ea, eb), -1.0, 1.0))
    return sims


def build_stage2_matrix(
    pairs: List[ConcurrentTaskPair],
    footprints: Dict[str, Dict[str, float]],
    text_sims: Dict[str, float],
    churn_by_task: Dict[str, float],
) -> np.ndarray:
    """Build 9-dimensional Stage 2 feature matrix with genuine similarities, churn, and agent heterogeneity."""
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
    return np.asarray(rows, dtype=np.float32) if rows else np.empty((0, len(STAGE2_FEATURE_COLUMNS)), dtype=np.float32)


def fit_nested_oof_calibrator(
    train_pairs: List[ConcurrentTaskPair],
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
    n_inner_splits: int = 3,
    use_monotone: bool = True,
) -> IsotonicProbabilityCalibrator:
    """Fit IsotonicProbabilityCalibrator strictly on nested out-of-fold Stage 2 predictions."""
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
                use_monotone_constraints=use_monotone,
            ).fit(X_train[in_tr], y_in_tr)
            oof_raw[in_va] = clf.predict_proba(X_train[in_va])
    else:
        oof_raw[:] = float(np.mean(y_train))

    return IsotonicProbabilityCalibrator().fit(oof_raw, y_train)


def _summarize_model_predictions(
    y_true: np.ndarray,
    repo_urls: List[str],
    preds_by_model: Dict[str, np.ndarray],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute point estimates, 95% cluster-bootstrap CIs, and paired significance vs BM25 Heuristic."""
    results: Dict[str, Any] = {}
    bm25_probs = preds_by_model.get("BM25 Heuristic")

    for name, probs in preds_by_model.items():
        cis = cluster_bootstrap_ci(y_true, probs, repo_urls, n_resamples=n_bootstrap, random_state=seed)
        entry: Dict[str, Any] = {k: {m: round(v, 4) for m, v in stats.items()} for k, stats in cis.items()}
        if bm25_probs is not None and name != "BM25 Heuristic":
            paired = paired_cluster_bootstrap_test(
                y_true, probs, bm25_probs, repo_urls, metric_key="pr_auc", n_resamples=n_bootstrap, random_state=seed
            )
            entry["paired_pr_auc_vs_bm25"] = {k: round(v, 4) for k, v in paired.items()}
        results[name] = entry
    return results


def _collect_stage1_eval(
    tasks: List[TaskRecord],
    ranked_lists: Dict[str, List[str]],
) -> Dict[str, float]:
    dedup = {t.task_id: t for t in tasks}
    r_lists: List[List[str]] = []
    g_truths: List[List[str]] = []
    for tid, task in dedup.items():
        if task.modified_files:
            r_lists.append(ranked_lists.get(tid, []))
            g_truths.append(task.modified_files)
    m = compute_stage1_metrics(r_lists, g_truths)
    m["n_eval_tasks"] = len(g_truths)
    return {k: round(float(v), 4) if isinstance(v, float) else v for k, v in m.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="CollisionGuard Unified Real-Data OOF Pipeline")
    parser.add_argument("--train-dev", type=str, default="data/splits/train_dev.parquet", help="Train/dev Parquet split")
    parser.add_argument("--holdout", type=str, default="data/splits/holdout_test.parquet", help="Locked holdout Parquet split")
    parser.add_argument("--snapshots-dir", type=str, default="data/interim/repo_snapshots", help="Pre-t0 repo snapshots directory")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to write pipeline JSON/Parquet outputs (default: outputs; outputs/synthetic with --synthetic)",
    )
    parser.add_argument("--n-splits", type=int, default=5, help="RepositoryGroupKFold splits")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Cluster-bootstrap resamples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--evaluate-holdout", action="store_true", help="Evaluate locked holdout_test after train_dev CV")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic benchmark mode")
    args = parser.parse_args()

    # A missing input used to fall back to synthetic data silently and overwrite the
    # committed real-data results in outputs/; require --synthetic for that instead.
    if not args.synthetic and not Path(args.train_dev).exists():
        parser.error(
            f"--train-dev {args.train_dev} does not exist. Create the splits first (README step 2) "
            "or pass --synthetic for a smoke run."
        )
    if args.evaluate_holdout and not args.synthetic and not Path(args.holdout).exists():
        parser.error(f"--evaluate-holdout was given but --holdout {args.holdout} does not exist.")
    if args.output_dir is None:
        args.output_dir = "outputs/synthetic" if args.synthetic else "outputs"

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    encoder = load_sentence_transformer("all-MiniLM-L6-v2")
    emb_cache: Dict[str, np.ndarray] = {}

    if not args.synthetic:
        train_pairs_all, repo_trees, snap_map, categories = load_pairs_from_parquet(
            args.train_dev, snapshots_dir=args.snapshots_dir
        )
        source_desc = args.train_dev
    else:
        logger.warning("Using synthetic benchmark tasks (--synthetic); writing to %s.", out_dir)
        tasks_syn, repo_trees = generate_synthetic_benchmark_tasks()
        raw_syn = build_concurrent_pairs(tasks_syn, max_pairs_per_repo=20)
        train_pairs_all = [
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
        categories = ["content" if p.label == 1 else "clean" for p in train_pairs_all]
        source_desc = "synthetic"

    if not train_pairs_all:
        raise RuntimeError("No evaluable pairs loaded for pipeline execution.")

    n_pairs = len(train_pairs_all)
    y_all = np.array([int(p.label or 0) for p in train_pairs_all], dtype=int)
    repos_all = [p.repo_url for p in train_pairs_all]
    text_sims = compute_issue_text_similarities(train_pairs_all, encoder, emb_cache)

    model_names = [
        "Base Rate",
        "Text Cosine",
        "BM25 Heuristic",
        "Logistic Regression",
        "Single-Stage No-Footprint",
        "CollisionGuard (Raw)",
        "CollisionGuard (Cal.)",
        "True Footprint Oracle",
        "Owhadi-Kareshk Post-Exec",
    ]
    oof_preds: Dict[str, np.ndarray] = {m: np.zeros(n_pairs, dtype=float) for m in model_names}
    oof_X_stage2 = np.zeros((n_pairs, len(STAGE2_FEATURE_COLUMNS)), dtype=np.float32)
    oof_ranked_lists: Dict[str, List[str]] = {}
    oof_churn_all: Dict[str, float] = {}

    cv = RepositoryGroupKFold(n_splits=min(args.n_splits, len(set(repos_all))), shuffle=True, random_state=args.seed)

    for fold_idx, (tr_idx, te_idx) in enumerate(cv.split(train_pairs_all), start=1):
        tr_pairs = [train_pairs_all[i] for i in tr_idx]
        te_pairs = [train_pairs_all[i] for i in te_idx]
        y_tr = y_all[tr_idx]

        # Collect BOTH task_a and task_b from train and test folds
        tr_tasks = list({t.task_id: t for p in tr_pairs for t in (p.task_a, p.task_b)}.values())
        te_tasks = list({t.task_id: t for p in te_pairs for t in (p.task_a, p.task_b)}.values())

        tr_fp, _, tr_churn = generate_out_of_fold_footprints(
            tr_tasks,
            repo_trees,
            n_splits=min(args.n_splits, max(2, len({t.repo_url for t in tr_tasks}))),
            random_state=args.seed + fold_idx,
            snapshots_dir=args.snapshots_dir,
            task_snapshot_map=snap_map,
            encoder=encoder,
            return_details=True,
        )
        te_fp, te_ranked, te_churn = fit_stage1_and_predict_footprints(
            tr_tasks,
            te_tasks,
            repo_trees,
            snapshots_dir=args.snapshots_dir,
            task_snapshot_map=snap_map,
            encoder=encoder,
            random_state=args.seed + fold_idx,
        )
        oof_ranked_lists.update(te_ranked)
        oof_churn_all.update(te_churn)

        X_tr = build_stage2_matrix(tr_pairs, tr_fp, text_sims, tr_churn)
        X_te = build_stage2_matrix(te_pairs, te_fp, text_sims, te_churn)
        oof_X_stage2[te_idx] = X_te

        # 1. Base Rate
        oof_preds["Base Rate"][te_idx] = BaseRateBaseline().fit(tr_pairs, y_tr).predict_proba(te_pairs)
        # 2. Text Cosine
        oof_preds["Text Cosine"][te_idx] = TextSimilarityBaseline().fit(tr_pairs, y_tr).predict_proba(te_pairs)
        # 3. BM25 Heuristic
        oof_preds["BM25 Heuristic"][te_idx] = BM25OverlapBaseline(repo_file_trees=repo_trees).fit(tr_pairs, y_tr).predict_proba(te_pairs)
        # 4. Logistic Regression over Stage 2 features
        lr_clf = LogisticRegressionBaseline(random_state=args.seed).fit(tr_pairs, y_tr, X=X_tr)
        oof_preds["Logistic Regression"][te_idx] = lr_clf.predict_proba(te_pairs, X=X_te)
        # 5. Single-Stage No-Footprint
        ss_churn = {p.pair_id: max(tr_churn.get(p.task_a.task_id, 0.0), tr_churn.get(p.task_b.task_id, 0.0)) for p in tr_pairs}
        ss_churn.update({p.pair_id: max(te_churn.get(p.task_a.task_id, 0.0), te_churn.get(p.task_b.task_id, 0.0)) for p in te_pairs})
        ss_clf = SingleStageNoFootprintBaseline(repo_churn_map=ss_churn, random_state=args.seed).fit(tr_pairs, y_tr)
        oof_preds["Single-Stage No-Footprint"][te_idx] = ss_clf.predict_proba(te_pairs)
        # 6. CollisionGuard Raw
        cg_raw = ConflictRiskClassifier(n_estimators=100, random_state=args.seed).fit(X_tr, y_tr)
        raw_te = cg_raw.predict_proba(X_te)
        oof_preds["CollisionGuard (Raw)"][te_idx] = raw_te
        # 7. CollisionGuard Calibrated (nested OOF isotonic calibrator)
        calibrator = fit_nested_oof_calibrator(tr_pairs, X_tr, y_tr, random_state=args.seed + fold_idx)
        oof_preds["CollisionGuard (Cal.)"][te_idx] = calibrator.calibrate(raw_te)
        # 8. True Footprint Oracle
        oof_preds["True Footprint Oracle"][te_idx] = TrueFileFootprintOracle(n_estimators=100, random_state=args.seed).fit(tr_pairs, y_tr).predict_proba(te_pairs)
        # 9. Owhadi-Kareshk Post-Exec
        oof_preds["Owhadi-Kareshk Post-Exec"][te_idx] = OwhadiKareshkPostExecBaseline(n_estimators=100, random_state=args.seed).fit(tr_pairs, y_tr).predict_proba(te_pairs)

    all_dev_tasks = [t for p in train_pairs_all for t in (p.task_a, p.task_b)]
    stage1_summary = _collect_stage1_eval(all_dev_tasks, oof_ranked_lists)
    stage2_summary = _summarize_model_predictions(
        y_all, repos_all, oof_preds, n_bootstrap=args.n_bootstrap, seed=args.seed
    )

    # Taxonomy-grouped TreeSHAP on OOF Stage 2 matrix
    shap_clf = ConflictRiskClassifier(n_estimators=100, random_state=args.seed).fit(oof_X_stage2, y_all)
    shap_grouped = ConflictRiskExplainer(shap_clf).compute_grouped_attributions(oof_X_stage2, categories)
    shap_path = out_dir / "shap_by_taxonomy.json"
    with open(shap_path, "w", encoding="utf-8") as f:
        json.dump(shap_grouped, f, indent=2)
    logger.info("Saved taxonomy-grouped TreeSHAP attributions to %s", shap_path)

    # Build pair-level predictions dataframe
    pred_rows = []
    for idx, p in enumerate(train_pairs_all):
        t0 = max(p.task_a.issue_created_at, p.task_b.issue_created_at)
        ag_a = p.task_a.agent_id or "unknown"
        ag_b = p.task_b.agent_id or "unknown"
        pred_rows.append(
            {
                "pair_id": p.pair_id,
                "split": "train_dev_oof",
                "repo_url": p.repo_url,
                "agent_a": ag_a,
                "agent_b": ag_b,
                "is_cross_agent": ag_a != ag_b,
                "t0": t0,
                "pr_created_at_a": p.task_a.pr_created_at,
                "pr_created_at_b": p.task_b.pr_created_at,
                "pr_closed_at_a": p.task_a.pr_closed_at,
                "pr_closed_at_b": p.task_b.pr_closed_at,
                "label": int(y_all[idx]),
                "primary_taxonomy": categories[idx],
                "prob_raw": float(oof_preds["CollisionGuard (Raw)"][idx]),
                "prob_cal": float(oof_preds["CollisionGuard (Cal.)"][idx]),
                "prob_bm25": float(oof_preds["BM25 Heuristic"][idx]),
                "prob_logreg": float(oof_preds["Logistic Regression"][idx]),
                "prob_single_stage": float(oof_preds["Single-Stage No-Footprint"][idx]),
                "prob_oracle": float(oof_preds["True Footprint Oracle"][idx]),
                "prob_owhadi": float(oof_preds["Owhadi-Kareshk Post-Exec"][idx]),
            }
        )

    results_payload: Dict[str, Any] = {
        "source": source_desc,
        "n_pairs": n_pairs,
        "n_repos": len(set(repos_all)),
        "conflict_rate": round(float(np.mean(y_all)), 4),
        "stage1_oof": stage1_summary,
        "stage2_oof": stage2_summary,
    }

    # Optional locked holdout evaluation
    if args.evaluate_holdout and Path(args.holdout).exists():
        hold_pairs, hold_trees, hold_snap_map, hold_cats = load_pairs_from_parquet(
            args.holdout, snapshots_dir=args.snapshots_dir
        )
        merged_trees = {**repo_trees, **hold_trees}
        merged_snap_map = {**snap_map, **hold_snap_map}
        hold_sims = compute_issue_text_similarities(hold_pairs, encoder, emb_cache)
        y_hold = np.array([int(p.label or 0) for p in hold_pairs], dtype=int)
        repos_hold = [p.repo_url for p in hold_pairs]

        dev_unique_tasks = list({t.task_id: t for p in train_pairs_all for t in (p.task_a, p.task_b)}.values())
        hold_unique_tasks = list({t.task_id: t for p in hold_pairs for t in (p.task_a, p.task_b)}.values())

        hold_fp, hold_ranked, hold_churn = fit_stage1_and_predict_footprints(
            dev_unique_tasks,
            hold_unique_tasks,
            merged_trees,
            snapshots_dir=args.snapshots_dir,
            task_snapshot_map=merged_snap_map,
            encoder=encoder,
            random_state=args.seed,
        )

        X_dev = oof_X_stage2
        dev_churn = oof_churn_all
        X_hold = build_stage2_matrix(hold_pairs, hold_fp, hold_sims, hold_churn)

        hold_preds: Dict[str, np.ndarray] = {}
        hold_preds["Base Rate"] = BaseRateBaseline().fit(train_pairs_all, y_all).predict_proba(hold_pairs)
        hold_preds["Text Cosine"] = TextSimilarityBaseline().fit(train_pairs_all, y_all).predict_proba(hold_pairs)
        hold_preds["BM25 Heuristic"] = BM25OverlapBaseline(repo_file_trees=merged_trees).fit(train_pairs_all, y_all).predict_proba(hold_pairs)
        hold_preds["Logistic Regression"] = LogisticRegressionBaseline(random_state=args.seed).fit(train_pairs_all, y_all, X=X_dev).predict_proba(hold_pairs, X=X_hold)

        all_ss_churn = {p.pair_id: max(dev_churn.get(p.task_a.task_id, 0.0), dev_churn.get(p.task_b.task_id, 0.0)) for p in train_pairs_all}
        all_ss_churn.update({p.pair_id: max(hold_churn.get(p.task_a.task_id, 0.0), hold_churn.get(p.task_b.task_id, 0.0)) for p in hold_pairs})
        hold_preds["Single-Stage No-Footprint"] = SingleStageNoFootprintBaseline(repo_churn_map=all_ss_churn, random_state=args.seed).fit(train_pairs_all, y_all).predict_proba(hold_pairs)

        cg_final = ConflictRiskClassifier(n_estimators=100, random_state=args.seed).fit(X_dev, y_all)
        raw_hold = cg_final.predict_proba(X_hold)
        hold_preds["CollisionGuard (Raw)"] = raw_hold
        cal_final = fit_nested_oof_calibrator(train_pairs_all, X_dev, y_all, random_state=args.seed)
        hold_preds["CollisionGuard (Cal.)"] = cal_final.calibrate(raw_hold)
        hold_preds["True Footprint Oracle"] = TrueFileFootprintOracle(n_estimators=100, random_state=args.seed).fit(train_pairs_all, y_all).predict_proba(hold_pairs)
        hold_preds["Owhadi-Kareshk Post-Exec"] = OwhadiKareshkPostExecBaseline(n_estimators=100, random_state=args.seed).fit(train_pairs_all, y_all).predict_proba(hold_pairs)

        results_payload["holdout_test"] = {
            "n_pairs": len(hold_pairs),
            "n_repos": len(set(repos_hold)),
            "stage1": _collect_stage1_eval(hold_unique_tasks, hold_ranked),
            "stage2": _summarize_model_predictions(
                y_hold, repos_hold, hold_preds, n_bootstrap=args.n_bootstrap, seed=args.seed
            ),
        }

        for idx, p in enumerate(hold_pairs):
            t0 = max(p.task_a.issue_created_at, p.task_b.issue_created_at)
            ag_a = p.task_a.agent_id or "unknown"
            ag_b = p.task_b.agent_id or "unknown"
            pred_rows.append(
                {
                    "pair_id": p.pair_id,
                    "split": "holdout_test",
                    "repo_url": p.repo_url,
                    "agent_a": ag_a,
                    "agent_b": ag_b,
                    "is_cross_agent": ag_a != ag_b,
                    "t0": t0,
                    "pr_created_at_a": p.task_a.pr_created_at,
                    "pr_created_at_b": p.task_b.pr_created_at,
                    "pr_closed_at_a": p.task_a.pr_closed_at,
                    "pr_closed_at_b": p.task_b.pr_closed_at,
                    "label": int(y_hold[idx]),
                    "primary_taxonomy": hold_cats[idx],
                    "prob_raw": float(hold_preds["CollisionGuard (Raw)"][idx]),
                    "prob_cal": float(hold_preds["CollisionGuard (Cal.)"][idx]),
                    "prob_bm25": float(hold_preds["BM25 Heuristic"][idx]),
                    "prob_logreg": float(hold_preds["Logistic Regression"][idx]),
                    "prob_single_stage": float(hold_preds["Single-Stage No-Footprint"][idx]),
                    "prob_oracle": float(hold_preds["True Footprint Oracle"][idx]),
                    "prob_owhadi": float(hold_preds["Owhadi-Kareshk Post-Exec"][idx]),
                }
            )

    oof_path = out_dir / "oof_predictions.parquet"
    pd.DataFrame(pred_rows).to_parquet(oof_path, index=False)
    res_path = out_dir / "pipeline_results.json"
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)

    logger.info("Saved pipeline results to %s and predictions to %s", res_path, oof_path)


if __name__ == "__main__":
    main()
