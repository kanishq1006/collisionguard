import numpy as np
import pandas as pd
import pytest

from collisionguard.conflict.model import ConflictRiskClassifier
from collisionguard.conflict.overlap import STAGE2_FEATURE_COLUMNS
from collisionguard.data.dataset import ConcurrentTaskPair, TaskRecord
from collisionguard.eval.interpretability import ConflictRiskExplainer
from collisionguard.eval.leakage import LeakageAuditor
from collisionguard.eval.split import TemporalTrainTestSplit, create_repo_holdout_split
from collisionguard.eval.taxonomy import (
    ConflictCategory,
    classify_pair_conflict,
    compute_taxonomy_metrics,
    parse_merge_tree_conflicts,
)


def test_shap_tree_explainer_dimensions():
    rng = np.random.default_rng(42)
    n_samples = 25
    n_features = len(STAGE2_FEATURE_COLUMNS)

    X = rng.uniform(0.0, 1.0, size=(n_samples, n_features))
    y = rng.choice([0, 1], size=n_samples)

    clf = ConflictRiskClassifier(n_estimators=15, min_child_samples=2, random_state=42)
    clf.fit(X, y)

    explainer = ConflictRiskExplainer(clf)
    shap_matrix = explainer.explain(X)

    # Check output shape
    assert shap_matrix.shape == (n_samples, n_features)
    assert np.all(np.isfinite(shap_matrix))

    # Mean absolute attributions
    attributions = explainer.compute_mean_abs_attributions(X)
    assert len(attributions) == n_features
    for col in STAGE2_FEATURE_COLUMNS:
        assert col in attributions
        assert attributions[col] >= 0.0

    # Top features
    top_3 = explainer.get_top_features(X, top_k=3)
    assert len(top_3) == 3
    # First top feature score must be >= second top feature score
    assert top_3[0][1] >= top_3[1][1]


def test_conflict_taxonomy_parser_modern():
    mock_modern_stdout = """
Auto-merging src/collisionguard/conflict/model.py
CONFLICT (content): Merge conflict in src/collisionguard/conflict/model.py
CONFLICT (modify/delete): config/settings.json deleted in HEAD and modified in branch-b
CONFLICT (add/add): Merge conflict in tests/test_new_feature.py
"""
    results = parse_merge_tree_conflicts(mock_modern_stdout)
    assert len(results) == 3

    categories = [cat for cat, _ in results]
    files = [f for _, f in results]

    assert ConflictCategory.CONTENT in categories
    assert ConflictCategory.MODIFY_DELETE in categories
    assert ConflictCategory.ADD_ADD in categories

    assert "src/collisionguard/conflict/model.py" in files
    assert "config/settings.json" in files
    assert "tests/test_new_feature.py" in files


def test_conflict_taxonomy_parser_legacy():
    mock_legacy_stdout = """
changed in both
  base   100644 1111111111111111111111111111111111111111 src/app.py
  our    100644 2222222222222222222222222222222222222222 src/app.py
  their  100644 3333333333333333333333333333333333333333 src/app.py
added in both
  our    100644 4444444444444444444444444444444444444444 schema.sql
  their  100644 5555555555555555555555555555555555555555 schema.sql
"""
    results = parse_merge_tree_conflicts(mock_legacy_stdout)
    assert len(results) == 2

    cat_map = dict(results)
    assert cat_map.get(ConflictCategory.CONTENT) == "src/app.py"
    assert cat_map.get(ConflictCategory.ADD_ADD) == "schema.sql"


def test_taxonomy_metrics_computation():
    y_true_cats = [
        ConflictCategory.CONTENT,
        ConflictCategory.CONTENT,
        ConflictCategory.MODIFY_DELETE,
        ConflictCategory.ADD_ADD,
        ConflictCategory.CLEAN,
    ]
    y_prob = [0.95, 0.85, 0.75, 0.65, 0.10]

    metrics = compute_taxonomy_metrics(y_true_cats, y_prob, threshold=0.5)

    assert "content" in metrics
    assert "modify_delete" in metrics
    assert "add_add" in metrics

    assert metrics["content"]["support"] == 2
    assert metrics["modify_delete"]["support"] == 1
    assert metrics["add_add"]["support"] == 1

    for cat_name, m in metrics.items():
        assert 0.0 <= m["precision"] <= 1.0
        assert 0.0 <= m["recall"] <= 1.0
        assert 0.0 <= m["pr_auc"] <= 1.0


def test_leakage_auditor_delta_checks():
    auditor = LeakageAuditor(random_state=42)
    base_t = pd.Timestamp("2025-01-01 10:00:00", tz="UTC")

    task = TaskRecord(
        task_id="T_AUDIT_1",
        repo_url="https://github.com/org/repo-audit",
        head_sha="sha1",
        issue_id="ISSUE_1",
        issue_title="Update authentication handler",
        issue_body="Refactor authentication session checks",
        issue_created_at=base_t - pd.Timedelta(hours=2),
        pr_created_at=base_t,
        pr_closed_at=base_t + pd.Timedelta(hours=2),
        modified_files=["src/auth.py", "src/tokens.py"],
    )

    c_title, c_body = auditor.contaminate_task(
        task,
        diff_summary="@@ -1,5 +1,5 @@ auth handler updates",
        commit_messages=["fix auth logic"],
    )

    # Contaminated text must leak actual modified file paths and diff tokens
    assert "src/auth.py" in c_title or "src/auth.py" in c_body
    assert "auth handler updates" in c_body

    # Audit retrieval hit rate on small repo
    repo_file_trees = {"https://github.com/org/repo-audit": ["src/auth.py", "src/tokens.py", "README.md"]}
    hit_report = auditor.audit_retrieval_hit_rate([task], repo_file_trees, top_k=10)

    assert hit_report["retrieval_mode"] == "unsupervised_rrf"
    assert hit_report["k"] == 10
    assert "clean_hit_at_k" in hit_report
    assert "contaminated_hit_at_k" in hit_report
    assert "hit_delta" in hit_report
    assert "clean_recall_at_k" in hit_report
    assert "contaminated_recall_at_k" in hit_report
    assert "recall_delta" in hit_report
    assert hit_report["contaminated_hit_at_k"] >= hit_report["clean_hit_at_k"]
    assert hit_report["contaminated_recall_at_k"] >= hit_report["clean_recall_at_k"]


def _make_pair(idx: int, repo: str, t0_iso: str, label: int) -> ConcurrentTaskPair:
    t0 = pd.to_datetime(t0_iso, utc=True)
    ta = TaskRecord(
        task_id=f"A_{idx}",
        repo_url=repo,
        issue_id=f"IA_{idx}",
        issue_title=f"Issue A {idx}",
        issue_body="Body A",
        issue_created_at=t0 - pd.Timedelta(hours=1),
        pr_created_at=t0,
        pr_closed_at=t0 + pd.Timedelta(hours=2),
        head_sha=f"shaA_{idx}",
    )
    tb = TaskRecord(
        task_id=f"B_{idx}",
        repo_url=repo,
        issue_id=f"IB_{idx}",
        issue_title=f"Issue B {idx}",
        issue_body="Body B",
        issue_created_at=t0,
        pr_created_at=t0 + pd.Timedelta(minutes=30),
        pr_closed_at=t0 + pd.Timedelta(hours=3),
        head_sha=f"shaB_{idx}",
    )
    return ConcurrentTaskPair(
        pair_id=f"P_{idx}",
        repo_url=repo,
        task_a=ta,
        task_b=tb,
        overlap_duration_hours=1.5,
        label=label,
    )


def test_create_repo_holdout_split_zero_overlap():
    pairs = []
    for r in range(10):
        repo = f"https://github.com/org/repo_{r}"
        lbl = 1 if r < 4 else 0
        pairs.append(_make_pair(r * 2, repo, f"2026-01-{r + 1:02d}T10:00:00Z", lbl))
        pairs.append(_make_pair(r * 2 + 1, repo, f"2026-01-{r + 1:02d}T12:00:00Z", lbl))

    train_dev, holdout = create_repo_holdout_split(pairs, holdout_frac=0.20, random_state=42)
    train_repos = {p.repo_url for p in train_dev}
    hold_repos = {p.repo_url for p in holdout}

    assert len(train_dev) > 0 and len(holdout) > 0
    assert len(train_repos & hold_repos) == 0
    assert len(hold_repos) == 2
    assert any(p.label == 1 for p in holdout) and any(p.label == 0 for p in holdout)


def test_temporal_train_test_split_chronological_order():
    pairs = [
        _make_pair(0, "https://github.com/org/r1", "2026-01-05T10:00:00Z", 1),
        _make_pair(1, "https://github.com/org/r2", "2026-01-01T10:00:00Z", 0),
        _make_pair(2, "https://github.com/org/r3", "2026-01-03T10:00:00Z", 1),
        _make_pair(3, "https://github.com/org/r4", "2026-01-02T10:00:00Z", 0),
        _make_pair(4, "https://github.com/org/r5", "2026-01-04T10:00:00Z", 0),
    ]
    splitter = TemporalTrainTestSplit(test_frac=0.20)
    train_pairs, test_pairs = splitter.split_data(pairs)

    assert len(train_pairs) == 4
    assert len(test_pairs) == 1
    max_train_t0 = max(max(p.task_a.issue_created_at, p.task_b.issue_created_at) for p in train_pairs)
    min_test_t0 = min(max(p.task_a.issue_created_at, p.task_b.issue_created_at) for p in test_pairs)
    assert max_train_t0 <= min_test_t0


def test_stage1_metrics_recall_at_precision_and_cluster_bootstrap():
    from collisionguard.eval.metrics import (
        cluster_bootstrap_ci,
        compute_stage1_metrics,
        paired_cluster_bootstrap_test,
        recall_at_precision,
    )

    ranked = [["a.py", "b.py", "c.py"], ["x.py", "y.py", "z.py"]]
    truths = [["a.py", "c.py"], ["y.py"]]
    s1 = compute_stage1_metrics(ranked, truths)
    assert s1["hit_at_10"] == 1.0
    assert s1["hit_at_50"] == 1.0
    assert s1["recall_at_10"] == 1.0
    assert pytest.approx(s1["mrr"], rel=1e-4) == 0.75
    assert 0.0 < s1["map"] <= 1.0

    y_true = np.array([1, 1, 1, 0, 0, 0, 1, 0, 1, 0])
    y_a = np.array([0.95, 0.90, 0.85, 0.40, 0.20, 0.10, 0.80, 0.30, 0.75, 0.15])
    y_b = np.array([0.55, 0.50, 0.60, 0.55, 0.45, 0.40, 0.52, 0.48, 0.51, 0.49])
    repos = [f"https://github.com/org/r{i // 2}" for i in range(10)]

    r_p50 = recall_at_precision(y_true, y_a, min_precision=0.50)
    assert r_p50 == 1.0

    cis = cluster_bootstrap_ci(y_true, y_a, repos, n_resamples=100, random_state=42)
    assert cis["pr_auc"]["ci_low"] <= cis["pr_auc"]["point"] <= cis["pr_auc"]["ci_high"]
    assert "recall_at_p50" in cis

    paired = paired_cluster_bootstrap_test(y_true, y_a, y_b, repos, metric_key="pr_auc", n_resamples=100, random_state=42)
    assert paired["delta"] > 0.0
    assert 0.0 <= paired["p_value"] <= 1.0


def test_oof_leakage_auditor_and_taxonomy_shap():
    from dataclasses import replace
    # Construct multi-repo pairs where pre-t0 titles don't mention file names, so OOF contamination inflates metrics
    pairs = []
    repo_trees = {}
    for i in range(8):
        repo = f"https://github.com/org/leak_repo_{i}"
        repo_trees[repo] = ["src/core.py", "src/helper.py", "tests/test_app.py", "README.md"]
        is_conf = (i % 2 == 0)
        mod_a = ["src/core.py"]
        mod_b = ["src/core.py"] if is_conf else ["README.md"]
        base_p = _make_pair(i, repo, f"2026-01-{i+1:02d}T10:00:00Z", 1 if is_conf else 0)
        ta = replace(base_p.task_a, issue_title="General request alpha", issue_body="Investigate runtime issue", modified_files=mod_a)
        tb = replace(base_p.task_b, issue_title="General request beta", issue_body="Improve behavior", modified_files=mod_b)
        pairs.append(replace(base_p, task_a=ta, task_b=tb))

    auditor = LeakageAuditor(random_state=42)
    res = auditor.audit_pipeline_leakage(pairs, repo_trees, n_splits=4)
    assert "clean_pr_auc" in res and "contaminated_pr_auc" in res
    assert res["contaminated_pr_auc"] >= res["clean_pr_auc"]

    # Taxonomy-grouped TreeSHAP
    rng = np.random.default_rng(7)
    X = rng.uniform(0.0, 1.0, size=(20, len(STAGE2_FEATURE_COLUMNS)))
    y = np.array([1 if i < 12 else 0 for i in range(20)])
    cats = ["content"] * 4 + ["modify_delete"] * 3 + ["add_add"] * 3 + ["rename_other"] * 2 + ["clean"] * 8
    clf = ConflictRiskClassifier(n_estimators=15, min_child_samples=2, random_state=42).fit(X, y)
    grouped = ConflictRiskExplainer(clf).compute_grouped_attributions(X, cats)

    assert set(grouped.keys()) == {"content", "modify_delete", "add_add", "rename_other", "clean"}
    assert grouped["content"]["count"] == 4
    assert grouped["rename_other"]["count"] == 2
    assert len(grouped["content"]["mean_abs_shap"]) == len(STAGE2_FEATURE_COLUMNS)
