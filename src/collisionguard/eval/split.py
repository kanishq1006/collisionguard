import json
import logging
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Set, Tuple, TypeVar

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from collisionguard.data.dataset import ConcurrentTaskPair, TaskRecord
from collisionguard.localization.cochange import CochangePatternMiner
from collisionguard.localization.ranker import (
    FootprintRanker,
    compute_pre_t0_file_history_stats,
    extract_candidate_features,
)
from collisionguard.localization.retrieval import HybridRetriever, load_sentence_transformer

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


_SNAPSHOT_INDEX_CACHE: Dict[str, Dict[str, Dict[str, Any]]] = {}
_TASK_STAGE1_FEAT_CACHE: Dict[Tuple[Any, ...], Tuple[List[List[float]], List[int], List[str], float]] = {}


def load_repo_snapshots_index(snapshots_dir: Optional[str | Path]) -> Dict[str, Dict[str, Any]]:
    """Load pre-t0 repository snapshots indexed by repo_url and file path."""
    if not snapshots_dir:
        return {}
    sdir = Path(snapshots_dir).resolve()
    if not sdir.exists():
        return {}
    cache_key = str(sdir)
    if cache_key in _SNAPSHOT_INDEX_CACHE:
        return _SNAPSHOT_INDEX_CACHE[cache_key]

    index: Dict[str, Dict[str, Any]] = {}
    for p in sorted(sdir.glob("*.json")):
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Pre-parse commit timestamps once for fast O(1) numeric < t_ref filtering
            from collisionguard.localization.ranker import parse_utc_epoch

            for c in data.get("commits") or []:
                if "_ts_epoch" not in c and c.get("committed_at"):
                    c["_ts_epoch"] = parse_utc_epoch(c["committed_at"])
            index[str(p)] = data
            # Also store relative/input-form keys matching task_snapshot_map entries
            rel_candidate = str(Path(snapshots_dir) / p.name)
            index[rel_candidate] = data
            repo_url = str(data.get("repo_url") or "")
            if repo_url and repo_url not in index:
                index[repo_url] = data
        except Exception as exc:
            logger.warning("Failed loading snapshot %s: %s", p, exc)
    _SNAPSHOT_INDEX_CACHE[cache_key] = index
    return index


def _build_task_stage1_context(
    task: TaskRecord,
    repo_file_trees: Dict[str, List[str]],
    retriever_cache: Dict[str, HybridRetriever],
    snapshot_index: Dict[str, Dict[str, Any]],
    encoder: Any,
    task_snapshot_map: Optional[Dict[str, str]] = None,
    miner_cache: Optional[Dict[str, CochangePatternMiner]] = None,
) -> Tuple[Optional[HybridRetriever], Optional[CochangePatternMiner], Dict[str, Dict[str, Any]], float]:
    """Resolve cached HybridRetriever, pre-t0 CochangePatternMiner, and churn stats for a task."""
    snap_key = (task_snapshot_map or {}).get(task.task_id) or task.repo_url
    snap = snapshot_index.get(snap_key) or snapshot_index.get(task.repo_url)

    from collections import OrderedDict

    cache_key = f"{task.repo_url}::{snap.get('snapshot_ref', 'default') if snap else 'default'}"
    if cache_key not in retriever_cache:
        tree = (snap.get("file_tree") if snap and snap.get("file_tree") else None) or repo_file_trees.get(task.repo_url, [])
        if len(retriever_cache) >= 16 and isinstance(retriever_cache, OrderedDict):
            retriever_cache.popitem(last=False)
        retriever_cache[cache_key] = HybridRetriever(tree, encoder=encoder) if tree else None  # type: ignore[assignment]
    elif isinstance(retriever_cache, OrderedDict):
        retriever_cache.move_to_end(cache_key)
    retriever = retriever_cache[cache_key]

    cochange_miner: Optional[CochangePatternMiner] = None
    history_stats: Dict[str, Dict[str, Any]] = {}
    repo_churn_14d = 0.0

    if snap and snap.get("commits"):
        from collisionguard.localization.ranker import parse_utc_epoch

        t_ref_ep = parse_utc_epoch(task.issue_created_at)
        if t_ref_ep is not None:
            pre_commits = [
                c for c in snap["commits"]
                if (c.get("_ts_epoch") if c.get("_ts_epoch") is not None else parse_utc_epoch(c.get("committed_at"))) is not None
                and (c.get("_ts_epoch") if c.get("_ts_epoch") is not None else parse_utc_epoch(c.get("committed_at"))) < t_ref_ep  # type: ignore[operator]
            ]
        else:
            pre_commits = []
        history_stats, repo_churn_14d = compute_pre_t0_file_history_stats(pre_commits, task.issue_created_at)

        m_key = f"{cache_key}::{len(pre_commits)}"
        if miner_cache is not None and m_key in miner_cache:
            if isinstance(miner_cache, OrderedDict):
                miner_cache.move_to_end(m_key)
            cochange_miner = miner_cache[m_key]
        elif pre_commits:
            commit_rows = [
                {"commit_sha": c.get("commit_sha", ""), "file_path": fp}
                for c in pre_commits
                for fp in (c.get("files") or [])
            ]
            miner = CochangePatternMiner()
            txs = miner.build_transactions(commit_rows)
            if txs:
                miner.fit(txs)
            cochange_miner = miner
            if miner_cache is not None:
                if len(miner_cache) >= 32 and isinstance(miner_cache, OrderedDict):
                    miner_cache.popitem(last=False)
                miner_cache[m_key] = miner

    return retriever, cochange_miner, history_stats, repo_churn_14d


def _build_stage1_rows(
    tasks: List[TaskRecord],
    repo_file_trees: Dict[str, List[str]],
    retriever_cache: Dict[str, HybridRetriever],
    snapshot_index: Dict[str, Dict[str, Any]],
    encoder: Any,
    retrieval_mode: str = "hybrid",
    task_snapshot_map: Optional[Dict[str, str]] = None,
    miner_cache: Optional[Dict[str, CochangePatternMiner]] = None,
) -> Tuple[List[List[float]], List[int], List[int], Dict[str, List[str]], Dict[str, List[Tuple[int, int]]], Dict[str, float]]:
    """Extract Stage 1 feature rows across tasks with cached retrievers and pre-t0 context."""
    feature_rows: List[List[float]] = []
    targets: List[int] = []
    groups: List[int] = []
    cand_paths_by_task: Dict[str, List[str]] = {}
    row_slices_by_task: Dict[str, List[Tuple[int, int]]] = {}
    repo_churn_by_task: Dict[str, float] = {}

    snap_dir_key = str(next(iter(snapshot_index.keys()), "")) if snapshot_index else ""
    for task in sorted(tasks, key=lambda t: t.repo_url):
        tree_override = repo_file_trees.get(task.repo_url) or []
        t_sig = (
            task.task_id,
            task.repo_url,
            retrieval_mode,
            task.issue_title,
            task.issue_body,
            str(task.issue_created_at),
            tuple(task.modified_files),
            (task_snapshot_map or {}).get(task.task_id, ""),
            snap_dir_key,
            len(tree_override),
            tree_override[0] if tree_override else "",
            tree_override[-1] if tree_override else "",
        )
        cached = _TASK_STAGE1_FEAT_CACHE.get(t_sig)
        if cached is not None:
            t_feats, t_targets, cands, churn_14d = cached
            repo_churn_by_task[task.task_id] = churn_14d
            cand_paths_by_task[task.task_id] = cands
            if cands:
                start_idx = len(feature_rows)
                feature_rows.extend(t_feats)
                targets.extend(t_targets)
                end_idx = len(feature_rows)
                groups.append(len(cands))
                row_slices_by_task.setdefault(task.task_id, []).append((start_idx, end_idx))
            continue

        retriever, cochange_miner, history_stats, churn_14d = _build_task_stage1_context(
            task=task,
            repo_file_trees=repo_file_trees,
            retriever_cache=retriever_cache,
            snapshot_index=snapshot_index,
            encoder=encoder,
            task_snapshot_map=task_snapshot_map,
            miner_cache=miner_cache,
        )
        repo_churn_by_task[task.task_id] = churn_14d
        if retriever is None or not retriever.file_paths:
            cand_paths_by_task[task.task_id] = []
            if len(_TASK_STAGE1_FEAT_CACHE) < 10000:
                _TASK_STAGE1_FEAT_CACHE[t_sig] = ([], [], [], churn_14d)
            continue

        retrieval_res = retriever.retrieve(task.issue_title, task.issue_body, retrieval_mode=retrieval_mode)
        cands = retrieval_res.candidate_files
        cand_paths_by_task[task.task_id] = cands
        if not cands:
            if len(_TASK_STAGE1_FEAT_CACHE) < 10000:
                _TASK_STAGE1_FEAT_CACHE[t_sig] = ([], [], [], churn_14d)
            continue

        modified_set = set(task.modified_files)
        t_feats_list: List[List[float]] = []
        t_targets_list: List[int] = []
        for cand_path in cands:
            feat = extract_candidate_features(
                candidate_path=cand_path,
                issue_title=task.issue_title,
                issue_body=task.issue_body,
                retrieval_result=retrieval_res,
                cochange_miner=cochange_miner,
                file_history_stats=history_stats,
                task_created_at=task.issue_created_at,
            )
            t_feats_list.append(list(feat.features.values()))
            t_targets_list.append(1 if cand_path in modified_set else 0)
        if len(_TASK_STAGE1_FEAT_CACHE) < 10000:
            _TASK_STAGE1_FEAT_CACHE[t_sig] = (t_feats_list, t_targets_list, cands, churn_14d)

        start_idx = len(feature_rows)
        feature_rows.extend(t_feats_list)
        targets.extend(t_targets_list)
        end_idx = len(feature_rows)
        groups.append(len(cands))
        row_slices_by_task.setdefault(task.task_id, []).append((start_idx, end_idx))

    return feature_rows, targets, groups, cand_paths_by_task, row_slices_by_task, repo_churn_by_task


def fit_stage1_and_predict_footprints(
    train_tasks: List[TaskRecord],
    target_tasks: List[TaskRecord],
    repo_file_trees: Dict[str, List[str]],
    snapshots_dir: Optional[str | Path] = None,
    task_snapshot_map: Optional[Dict[str, str]] = None,
    encoder: Optional[Any] = None,
    retrieval_mode: str = "hybrid",
    random_state: int = 42,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, List[str]], Dict[str, float]]:
    """Train Stage 1 FootprintRanker on `train_tasks` and predict footprints for `target_tasks`."""
    from collections import OrderedDict

    enc = encoder or load_sentence_transformer("all-MiniLM-L6-v2")
    snap_index = load_repo_snapshots_index(snapshots_dir)
    retriever_cache: Dict[str, HybridRetriever] = OrderedDict()
    miner_cache: Dict[str, CochangePatternMiner] = OrderedDict()

    tr_X, tr_y, tr_groups, _, _, _ = _build_stage1_rows(
        tasks=train_tasks,
        repo_file_trees=repo_file_trees,
        retriever_cache=retriever_cache,
        snapshot_index=snap_index,
        encoder=enc,
        retrieval_mode=retrieval_mode,
        task_snapshot_map=task_snapshot_map,
        miner_cache=miner_cache,
    )

    ranker: Optional[FootprintRanker] = None
    if tr_X and tr_groups:
        ranker = FootprintRanker(n_estimators=50, random_state=random_state)
        ranker.fit(np.array(tr_X), np.array(tr_y), tr_groups)

    te_X, _, _, cand_paths_by_task, slices_by_task, churn_by_task = _build_stage1_rows(
        tasks=target_tasks,
        repo_file_trees=repo_file_trees,
        retriever_cache=retriever_cache,
        snapshot_index=snap_index,
        encoder=enc,
        retrieval_mode=retrieval_mode,
        task_snapshot_map=task_snapshot_map,
        miner_cache=miner_cache,
    )

    footprints: Dict[str, Dict[str, float]] = {}
    ranked_lists: Dict[str, List[str]] = {}
    if ranker is not None and te_X:
        all_probs = ranker.predict_probabilities(np.array(te_X))
        for task in target_tasks:
            cands = cand_paths_by_task.get(task.task_id, [])
            sl_list = slices_by_task.get(task.task_id, [])
            if not cands or not sl_list:
                footprints[task.task_id] = {}
                ranked_lists[task.task_id] = []
                continue
            s_i, e_i = sl_list[0]
            probs = all_probs[s_i:e_i]
            footprints[task.task_id] = {cands[i]: float(probs[i]) for i in range(len(cands))}
            order = np.argsort(probs)[::-1]
            ranked_lists[task.task_id] = [cands[int(i)] for i in order]
    else:
        for task in target_tasks:
            cands = cand_paths_by_task.get(task.task_id, [])
            footprints[task.task_id] = {c: 0.5 for c in cands}
            ranked_lists[task.task_id] = list(cands)

    return footprints, ranked_lists, churn_by_task


def generate_out_of_fold_footprints(
    tasks: List[TaskRecord],
    repo_file_trees: Dict[str, List[str]],
    n_splits: int = 5,
    random_state: int = 42,
    snapshots_dir: Optional[str | Path] = None,
    task_snapshot_map: Optional[Dict[str, str]] = None,
    encoder: Optional[Any] = None,
    retrieval_mode: str = "hybrid",
    return_details: bool = False,
) -> Any:
    """Produce out-of-fold Stage 1 candidate probability distributions P(f in Footprint_task).

    Caches HybridRetriever per repository/snapshot and injects pre-t0 CochangePatternMiner
    and 30d/90d/all-time commit churn history when snapshots are available.
    """
    unique_tasks_by_id: Dict[str, TaskRecord] = {t.task_id: t for t in tasks}
    dedup_tasks = list(unique_tasks_by_id.values())

    by_repo: Dict[str, List[TaskRecord]] = {}
    for t in dedup_tasks:
        by_repo.setdefault(t.repo_url, []).append(t)

    unique_repos = np.array(sorted(list(by_repo.keys())))
    if len(unique_repos) < n_splits:
        n_splits = max(2, len(unique_repos))

    rng = np.random.default_rng(random_state)
    rng.shuffle(unique_repos)

    splits = np.array_split(unique_repos, n_splits)
    oof_predictions: Dict[str, Dict[str, float]] = {}
    oof_ranked_lists: Dict[str, List[str]] = {}
    oof_churn_14d: Dict[str, float] = {}

    from collections import OrderedDict

    enc = encoder or load_sentence_transformer("all-MiniLM-L6-v2")
    snap_index = load_repo_snapshots_index(snapshots_dir)
    retriever_cache: Dict[str, HybridRetriever] = OrderedDict()
    miner_cache: Dict[str, CochangePatternMiner] = OrderedDict()

    for val_repos in splits:
        val_repo_set = set(val_repos)
        train_tasks = [t for r, r_tasks in by_repo.items() if r not in val_repo_set for t in r_tasks]
        val_tasks = [t for r, r_tasks in by_repo.items() if r in val_repo_set for t in r_tasks]

        if not train_tasks or not val_tasks:
            continue

        tr_X, tr_y, tr_groups, _, _, _ = _build_stage1_rows(
            tasks=train_tasks,
            repo_file_trees=repo_file_trees,
            retriever_cache=retriever_cache,
            snapshot_index=snap_index,
            encoder=enc,
            retrieval_mode=retrieval_mode,
            task_snapshot_map=task_snapshot_map,
            miner_cache=miner_cache,
        )

        if not tr_X or not tr_groups:
            continue

        ranker = FootprintRanker(n_estimators=50, random_state=random_state)
        ranker.fit(np.array(tr_X), np.array(tr_y), tr_groups)

        va_X, _, _, cand_paths_by_task, slices_by_task, churn_by_task = _build_stage1_rows(
            tasks=val_tasks,
            repo_file_trees=repo_file_trees,
            retriever_cache=retriever_cache,
            snapshot_index=snap_index,
            encoder=enc,
            retrieval_mode=retrieval_mode,
            task_snapshot_map=task_snapshot_map,
            miner_cache=miner_cache,
        )
        oof_churn_14d.update(churn_by_task)

        if va_X:
            all_probs = ranker.predict_probabilities(np.array(va_X))
            for task in val_tasks:
                cands = cand_paths_by_task.get(task.task_id, [])
                sl_list = slices_by_task.get(task.task_id, [])
                if cands and sl_list:
                    s_i, e_i = sl_list[0]
                    probs = all_probs[s_i:e_i]
                    oof_predictions[task.task_id] = {cands[i]: float(probs[i]) for i in range(len(cands))}
                    order = np.argsort(probs)[::-1]
                    oof_ranked_lists[task.task_id] = [cands[int(i)] for i in order]
                else:
                    oof_predictions[task.task_id] = {}
                    oof_ranked_lists[task.task_id] = []
        else:
            for task in val_tasks:
                oof_predictions[task.task_id] = {}
                oof_ranked_lists[task.task_id] = []

    if return_details:
        return oof_predictions, oof_ranked_lists, oof_churn_14d
    return oof_predictions
