import logging
from typing import Any, Dict, Generator, List, Optional, Set, Tuple, TypeVar

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from collisionguard.data.dataset import ConcurrentTaskPair, TaskRecord
from collisionguard.localization.ranker import FootprintRanker, extract_candidate_features
from collisionguard.localization.retrieval import HybridRetriever

logger = logging.getLogger(__name__)

T = TypeVar("T")


def _extract_repo_url(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("repo_url") or item.get("repo") or "")
    return str(getattr(item, "repo_url", getattr(item, "repo", "")))


def _extract_pair_label(item: Any) -> int:
    if isinstance(item, dict):
        is_conf = item.get("is_conflict")
        lbl = item.get("label")
    else:
        is_conf = getattr(item, "is_conflict", None)
        lbl = getattr(item, "label", None)

    for val in (is_conf, lbl):
        if val is None or (isinstance(val, float) and pd.isna(val)):
            continue
        if isinstance(val, bool):
            return 1 if val else 0
        if isinstance(val, (int, float, np.integer, np.floating)):
            return 1 if int(val) == 1 else 0
        s = str(val).strip().upper()
        if s in ("1", "TRUE", "CONFLICT"):
            return 1
        if s in ("0", "FALSE", "CLEAN"):
            return 0
    return 0


def _extract_dispatch_t0(item: Any) -> pd.Timestamp:
    """Extract canonical dispatch timestamp t0 for a pair (latest issue_created_at or pr_created_at)."""
    candidates = []
    if isinstance(item, dict):
        for k in ("t0", "issue_created_at_b", "issue_created_at_a", "issue_created_at", "pr_created_at_b", "pr_created_at_a"):
            v = item.get(k)
            if v is not None and not pd.isna(v):
                candidates.append(pd.to_datetime(v, utc=True))
    else:
        ta = getattr(item, "task_a", None)
        tb = getattr(item, "task_b", None)
        for t in (ta, tb):
            if t is not None:
                v = getattr(t, "issue_created_at", None) or getattr(t, "pr_created_at", None)
                if v is not None:
                    candidates.append(pd.to_datetime(v, utc=True))
        if not candidates:
            v = getattr(item, "issue_created_at", None) or getattr(item, "pr_created_at", None)
            if v is not None:
                candidates.append(pd.to_datetime(v, utc=True))
    if not candidates:
        raise ValueError("Item lacks issue_created_at / pr_created_at timestamp required for temporal split.")
    return max(candidates)


def create_repo_holdout_split(
    pairs: List[ConcurrentTaskPair] | pd.DataFrame,
    holdout_frac: float = 0.20,
    random_state: int = 42,
) -> Tuple[Any, Any]:
    """Partition pairs into (train_dev, holdout_test) stratified by repo conflict presence.

    Enforces strict unseen-repository isolation: zero `repo_url` overlap between splits.
    """
    if not 0.0 < holdout_frac < 1.0:
        raise ValueError(f"holdout_frac must be in (0, 1), got {holdout_frac}")

    is_df = isinstance(pairs, pd.DataFrame)
    records = pairs.to_dict("records") if is_df else list(pairs)
    if not records:
        if is_df:
            return pairs.copy(), pairs.iloc[0:0].copy()
        return [], []

    repo_has_conflict: Dict[str, int] = {}
    for rec in records:
        repo = _extract_repo_url(rec)
        lbl = _extract_pair_label(rec)
        repo_has_conflict[repo] = max(repo_has_conflict.get(repo, 0), lbl)

    unique_repos = sorted(repo_has_conflict.keys())
    if len(unique_repos) < 2:
        raise ValueError(f"Need at least 2 unique repositories for holdout split, got {len(unique_repos)}")

    rng = np.random.default_rng(random_state)
    pos_repos = [r for r in unique_repos if repo_has_conflict[r] == 1]
    neg_repos = [r for r in unique_repos if repo_has_conflict[r] == 0]
    rng.shuffle(pos_repos)
    rng.shuffle(neg_repos)

    holdout_repos: Set[str] = set()
    for stratum in (pos_repos, neg_repos):
        if not stratum:
            continue
        n_hold = int(round(len(stratum) * holdout_frac))
        if len(stratum) >= 2:
            n_hold = max(1, min(len(stratum) - 1, n_hold))
        else:
            n_hold = 0
        holdout_repos.update(stratum[:n_hold])

    # Fallback in case total repos is very small (e.g. 1 pos, 1 neg)
    if not holdout_repos:
        n_hold = max(1, int(round(len(unique_repos) * holdout_frac)))
        shuffled = list(unique_repos)
        rng.shuffle(shuffled)
        holdout_repos.update(shuffled[:n_hold])

    train_idx: List[int] = []
    holdout_idx: List[int] = []
    for idx, rec in enumerate(records):
        if _extract_repo_url(rec) in holdout_repos:
            holdout_idx.append(idx)
        else:
            train_idx.append(idx)

    if is_df:
        train_dev = pairs.iloc[train_idx].reset_index(drop=True)
        holdout_test = pairs.iloc[holdout_idx].reset_index(drop=True)
        train_repo_set = set(train_dev["repo_url"].astype(str)) if "repo_url" in train_dev.columns else set()
        hold_repo_set = set(holdout_test["repo_url"].astype(str)) if "repo_url" in holdout_test.columns else set()
    else:
        train_dev = [records[i] for i in train_idx]
        holdout_test = [records[i] for i in holdout_idx]
        train_repo_set = {_extract_repo_url(r) for r in train_dev}
        hold_repo_set = {_extract_repo_url(r) for r in holdout_test}

    overlap = train_repo_set & hold_repo_set
    if overlap:
        raise RuntimeError(f"Repository overlap detected in holdout split: {overlap}")

    logger.info(
        "Created repo holdout split: %d train_dev (%d repos), %d holdout_test (%d repos)",
        len(train_dev),
        len(train_repo_set),
        len(holdout_test),
        len(hold_repo_set),
    )
    return train_dev, holdout_test


class TemporalTrainTestSplit:
    """Chronological train/test splitter ordered strictly by dispatch time t0."""

    def __init__(self, test_frac: float = 0.20, cutoff_timestamp: Optional[str | pd.Timestamp] = None):
        if not 0.0 < test_frac < 1.0:
            raise ValueError(f"test_frac must be in (0, 1), got {test_frac}")
        self.test_frac = float(test_frac)
        self.cutoff_timestamp = pd.to_datetime(cutoff_timestamp, utc=True) if cutoff_timestamp is not None else None

    def split(self, data: List[ConcurrentTaskPair] | pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Return (train_idx, test_idx) enforcing max(train t0) <= min(test t0) with zero tie mixing."""
        is_df = isinstance(data, pd.DataFrame)
        records = data.to_dict("records") if is_df else list(data)
        n = len(records)
        if n < 2:
            raise ValueError(f"TemporalTrainTestSplit requires at least 2 records, got {n}")

        timestamps = [_extract_dispatch_t0(rec) for rec in records]
        order = sorted(range(n), key=lambda i: timestamps[i])

        if self.cutoff_timestamp is not None:
            train_idx = [i for i in order if timestamps[i] < self.cutoff_timestamp]
            test_idx = [i for i in order if timestamps[i] >= self.cutoff_timestamp]
        else:
            split_pos = max(1, min(n - 1, int(round(n * (1.0 - self.test_frac)))))
            cutoff_ts = timestamps[order[split_pos]]
            # Keep identical timestamps strictly on the test side unless all records before split_pos share cutoff_ts
            train_idx = [i for i in order if timestamps[i] < cutoff_ts]
            if not train_idx:
                train_idx = [i for i in order if timestamps[i] <= cutoff_ts]
                test_idx = [i for i in order if timestamps[i] > cutoff_ts]
            else:
                test_idx = [i for i in order if timestamps[i] >= cutoff_ts]

        if not train_idx or not test_idx:
            raise ValueError("Unable to produce non-empty chronological train and test partitions.")

        max_train_t0 = max(timestamps[i] for i in train_idx)
        min_test_t0 = min(timestamps[i] for i in test_idx)
        if max_train_t0 > min_test_t0:
            raise RuntimeError(f"Chronological ordering violated: {max_train_t0} > {min_test_t0}")

        return np.array(train_idx, dtype=int), np.array(test_idx, dtype=int)

    def split_data(self, data: List[ConcurrentTaskPair] | pd.DataFrame) -> Tuple[Any, Any]:
        """Return sliced (train_data, test_data) chronologically partitioned by t0."""
        train_idx, test_idx = self.split(data)
        if isinstance(data, pd.DataFrame):
            return data.iloc[train_idx].reset_index(drop=True), data.iloc[test_idx].reset_index(drop=True)
        return [data[i] for i in train_idx], [data[i] for i in test_idx]


class RepositoryGroupKFold:
    """Strict repository-grouped K-Fold cross-validator preventing entity leakage."""

    def __init__(self, n_splits: int = 5, shuffle: bool = True, random_state: int = 42):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(
        self,
        data: List[ConcurrentTaskPair] | pd.DataFrame,
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """Generate indices for training and validation splits grouped strictly by repo_url.

        Guarantees that repositories in validation never appear in the training split.
        """
        if isinstance(data, pd.DataFrame):
            repos = data["repo_url"].values
            n_samples = len(data)
        else:
            repos = np.array([p.repo_url for p in data])
            n_samples = len(data)

        unique_repos = np.unique(repos)
        if len(unique_repos) < self.n_splits:
            raise ValueError(
                f"Number of unique repositories ({len(unique_repos)}) must be greater than or equal to n_splits ({self.n_splits})"
            )

        if self.shuffle:
            rng = np.random.default_rng(self.random_state)
            rng.shuffle(unique_repos)
            repo_order = {repo: idx for idx, repo in enumerate(unique_repos)}
            group_codes = np.array([repo_order[r] for r in repos])
        else:
            group_codes = repos

        gkf = GroupKFold(n_splits=self.n_splits)
        dummy_X = np.zeros(n_samples)

        for fold, (train_idx, val_idx) in enumerate(gkf.split(dummy_X, groups=group_codes)):
            train_repos: Set[str] = set(repos[train_idx])
            val_repos: Set[str] = set(repos[val_idx])

            # Enforce entity leakage invariant
            leakage = train_repos & val_repos
            if leakage:
                raise RuntimeError(f"Entity leakage detected in fold {fold}: {leakage}")

            logger.info(
                "Fold %d: %d train samples (%d repos), %d val samples (%d repos)",
                fold + 1,
                len(train_idx),
                len(train_repos),
                len(val_idx),
                len(val_repos),
            )
            yield train_idx, val_idx


def generate_out_of_fold_footprints(
    tasks: List[TaskRecord],
    repo_file_trees: Dict[str, List[str]],
    n_splits: int = 5,
    random_state: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Produce out-of-fold Stage 1 candidate probability distributions P(f in Footprint_task).

    Stage 2 must ingest candidate probabilities generated on held-out repositories
    to prevent optimistic footprint overfitting.
    """
    by_repo: Dict[str, List[TaskRecord]] = {}
    for t in tasks:
        by_repo.setdefault(t.repo_url, []).append(t)

    unique_repos = np.array(sorted(list(by_repo.keys())))
    if len(unique_repos) < n_splits:
        # Fall back to self-predictions if repository count is smaller than folds
        n_splits = max(2, len(unique_repos))

    rng = np.random.default_rng(random_state)
    rng.shuffle(unique_repos)

    splits = np.array_split(unique_repos, n_splits)
    oof_predictions: Dict[str, Dict[str, float]] = {}

    for fold_idx, val_repos in enumerate(splits):
        val_repo_set = set(val_repos)
        train_tasks = [t for r, r_tasks in by_repo.items() if r not in val_repo_set for t in r_tasks]
        val_tasks = [t for r, r_tasks in by_repo.items() if r in val_repo_set for t in r_tasks]

        if not train_tasks or not val_tasks:
            continue

        # Build Stage 1 training matrix for train_tasks
        train_feature_rows: List[List[float]] = []
        train_targets: List[int] = []
        train_groups: List[int] = []

        for task in train_tasks:
            repo_files = repo_file_trees.get(task.repo_url, [])
            if not repo_files:
                continue
            retriever = HybridRetriever(repo_files)
            retrieval_res = retriever.retrieve(task.issue_title, task.issue_body)

            modified_set = set(task.modified_files)
            task_cand_count = len(retrieval_res.candidate_files)
            if task_cand_count == 0:
                continue

            for cand_path in retrieval_res.candidate_files:
                feat = extract_candidate_features(
                    candidate_path=cand_path,
                    issue_title=task.issue_title,
                    issue_body=task.issue_body,
                    retrieval_result=retrieval_res,
                )
                train_feature_rows.append(list(feat.features.values()))
                train_targets.append(1 if cand_path in modified_set else 0)

            train_groups.append(task_cand_count)

        if not train_feature_rows:
            continue

        ranker = FootprintRanker(n_estimators=50, random_state=random_state)
        ranker.fit(np.array(train_feature_rows), np.array(train_targets), train_groups)

        # Generate out-of-fold predictions for val_tasks
        for task in val_tasks:
            repo_files = repo_file_trees.get(task.repo_url, [])
            if not repo_files:
                oof_predictions[task.task_id] = {}
                continue
            retriever = HybridRetriever(repo_files)
            retrieval_res = retriever.retrieve(task.issue_title, task.issue_body)

            val_feature_rows: List[List[float]] = []
            cand_paths: List[str] = []

            for cand_path in retrieval_res.candidate_files:
                feat = extract_candidate_features(
                    candidate_path=cand_path,
                    issue_title=task.issue_title,
                    issue_body=task.issue_body,
                    retrieval_result=retrieval_res,
                )
                val_feature_rows.append(list(feat.features.values()))
                cand_paths.append(cand_path)

            if val_feature_rows:
                probs = ranker.predict_probabilities(np.array(val_feature_rows))
                oof_predictions[task.task_id] = {
                    cand_paths[i]: float(probs[i]) for i in range(len(cand_paths))
                }
            else:
                oof_predictions[task.task_id] = {}

    return oof_predictions
