"""Evaluation, validation splitting, baselines, interpretability, taxonomy, leakage, and metric modules."""

from collisionguard.eval.baselines import (
    BaseConflictBaseline,
    BaseRateBaseline,
    BM25OverlapBaseline,
    LogisticRegressionBaseline,
    OwhadiKareshkPostExecBaseline,
    SingleStageNoFootprintBaseline,
    TextSimilarityBaseline,
    TrueFileFootprintOracle,
)
from collisionguard.eval.interpretability import ConflictRiskExplainer
from collisionguard.eval.leakage import LeakageAuditor
from collisionguard.eval.metrics import (
    cluster_bootstrap_ci,
    compute_classification_metrics,
    compute_pareto_frontier,
    compute_stage1_metrics,
    hit_at_k,
    mean_average_precision,
    mean_reciprocal_rank,
    paired_cluster_bootstrap_test,
    recall_at_k,
    recall_at_precision,
)
from collisionguard.eval.split import (
    RepositoryGroupKFold,
    TemporalTrainTestSplit,
    create_repo_holdout_split,
    fit_stage1_and_predict_footprints,
    generate_out_of_fold_footprints,
    load_repo_snapshots_index,
)
from collisionguard.eval.taxonomy import (
    ConflictCategory,
    classify_pair_conflict,
    compute_taxonomy_metrics,
    parse_merge_tree_conflicts,
)

__all__ = [
    "RepositoryGroupKFold",
    "TemporalTrainTestSplit",
    "create_repo_holdout_split",
    "fit_stage1_and_predict_footprints",
    "generate_out_of_fold_footprints",
    "load_repo_snapshots_index",
    "BaseConflictBaseline",
    "BaseRateBaseline",
    "TextSimilarityBaseline",
    "BM25OverlapBaseline",
    "LogisticRegressionBaseline",
    "SingleStageNoFootprintBaseline",
    "OwhadiKareshkPostExecBaseline",
    "TrueFileFootprintOracle",
    "ConflictRiskExplainer",
    "ConflictCategory",
    "classify_pair_conflict",
    "compute_taxonomy_metrics",
    "parse_merge_tree_conflicts",
    "LeakageAuditor",
    "compute_classification_metrics",
    "compute_pareto_frontier",
    "compute_stage1_metrics",
    "hit_at_k",
    "recall_at_k",
    "mean_average_precision",
    "mean_reciprocal_rank",
    "recall_at_precision",
    "cluster_bootstrap_ci",
    "paired_cluster_bootstrap_test",
]
