from dataclasses import dataclass, field
from datetime import datetime
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

logger = logging.getLogger(__name__)


def clean_posix_path(path: str) -> str:
    """Normalize file path to POSIX and strip git status / conflict marker artifacts."""
    if not path:
        return ""
    clean = str(path).replace("\\", "/").strip().strip("'\"")

    # Strip diff / git merge status prefixes
    if "\t" in clean:
        clean = clean.split("\t")[-1].strip()

    if "CONFLICT" in clean and " in " in clean:
        clean = clean.split(" in ")[-1].strip()

    if clean.startswith("Auto-merging "):
        clean = clean.replace("Auto-merging ", "").strip()

    clean = clean.lstrip("/")
    return clean


@dataclass(frozen=True)
class TaskRecord:

    """Represents an atomic issue-linked task execution instance."""

    task_id: str
    repo_url: str
    issue_id: str
    issue_title: str
    issue_body: str
    issue_created_at: pd.Timestamp
    pr_created_at: pd.Timestamp
    pr_closed_at: pd.Timestamp
    modified_files: List[str] = field(default_factory=list)
    agent_id: Optional[str] = None
    merged_at: Optional[datetime] = None
    closed_at: Optional[datetime] = None
    base_sha: Optional[str] = None
    head_sha: Optional[str] = None


@dataclass(frozen=True)
class ConcurrentTaskPair:
    """Represents a co-active pair of tasks executing concurrently in a repository."""

    pair_id: str
    repo_url: str
    task_a: TaskRecord
    task_b: TaskRecord
    overlap_duration_hours: float
    base_commit: Optional[str] = None
    label: Optional[int] = None
    conflict_files: List[str] = field(default_factory=list)


def verify_temporal_validity(
    issue_created_at: str | datetime | pd.Timestamp,
    pr_created_at: str | datetime | pd.Timestamp,
) -> bool:
    """Enforce strict temporal validity: T_issue <= T_pr_open.

    Tasks whose issue was created after the PR was opened represent post-hoc
    retroactive tracking and violate pre-execution prediction assumptions.
    """
    try:
        ts_issue = pd.to_datetime(issue_created_at, utc=True)
        ts_pr = pd.to_datetime(pr_created_at, utc=True)
        return bool(ts_issue <= ts_pr)
    except Exception as exc:
        logger.warning("Timestamp parsing failed during temporal check: %s", exc)
        return False


def sanitize_task_record(raw: Dict[str, Any]) -> Optional[TaskRecord]:
    """Parse raw dictionary into TaskRecord, enforcing temporal leakage filters."""
    issue_time = raw.get("issue_created_at")
    pr_time = raw.get("pr_created_at")

    if not issue_time or not pr_time:
        return None

    if not verify_temporal_validity(issue_time, pr_time):
        logger.debug(
            "Rejecting task %s due to temporal leakage: issue_created (%s) > pr_created (%s)",
            raw.get("pr_id"),
            issue_time,
            pr_time,
        )
        return None

    title = str(raw.get("issue_title") or "").strip()
    body = str(raw.get("issue_body") or "").strip()

    # Reject records where both title and body are empty
    if not title and not body:
        logger.debug("Rejecting task %s with empty issue title and body", raw.get("pr_id"))
        return None

    raw_modified = list(raw.get("modified_files") or [])
    clean_modified = [clean_posix_path(p) for p in raw_modified if clean_posix_path(p)]

    merged_raw = raw.get("merged_at")
    closed_raw = raw.get("closed_at") or raw.get("pr_closed_at")
    merged_at = pd.to_datetime(merged_raw, utc=True) if merged_raw else None
    closed_at = pd.to_datetime(closed_raw, utc=True) if closed_raw else None

    return TaskRecord(
        task_id=str(raw.get("pr_id") or raw.get("task_id")),
        repo_url=str(raw.get("repo_url") or "").strip(),
        issue_id=str(raw.get("issue_id") or "").strip(),
        issue_title=title,
        issue_body=body,
        issue_created_at=pd.to_datetime(issue_time, utc=True),
        pr_created_at=pd.to_datetime(pr_time, utc=True),
        pr_closed_at=pd.to_datetime(raw.get("pr_closed_at") or pr_time, utc=True),
        modified_files=clean_modified,
        agent_id=str(raw["agent_id"]).strip() if raw.get("agent_id") else None,
        merged_at=merged_at,
        closed_at=closed_at,
        base_sha=str(raw["base_sha"]).strip() if raw.get("base_sha") else None,
        head_sha=str(raw["head_sha"]).strip() if raw.get("head_sha") else None,
    )


def build_concurrent_pairs(
    tasks: List[TaskRecord],
    max_pairs_per_repo: int = 30,
) -> List[ConcurrentTaskPair]:
    """Identify co-active task pairs within repositories.

    Two tasks P_A and P_B are co-active if their execution intervals overlap:
        [T_open,A, T_close,A] ∩ [T_open,B, T_close,B] ≠ ∅
    Capped per repository to prevent single-project dominance.
    """
    by_repo: Dict[str, List[TaskRecord]] = {}
    for t in tasks:
        by_repo.setdefault(t.repo_url, []).append(t)

    pairs: List[ConcurrentTaskPair] = []

    for repo_url, repo_tasks in by_repo.items():
        repo_tasks_sorted = sorted(repo_tasks, key=lambda t: (t.pr_created_at, t.task_id))
        repo_pairs = []
        n = len(repo_tasks_sorted)
        for i in range(n):
            t_a = repo_tasks_sorted[i]
            for j in range(i + 1, n):
                t_b = repo_tasks_sorted[j]

                # Since repo_tasks_sorted is ordered by pr_created_at, no later task can overlap t_a
                if t_b.pr_created_at > t_a.pr_closed_at:
                    break

                # Calculate overlap interval
                start_overlap = max(t_a.pr_created_at, t_b.pr_created_at)
                end_overlap = min(t_a.pr_closed_at, t_b.pr_closed_at)

                if start_overlap <= end_overlap:
                    overlap_hours = (end_overlap - start_overlap).total_seconds() / 3600.0
                    pair = ConcurrentTaskPair(
                        pair_id=f"{t_a.task_id}_{t_b.task_id}",
                        repo_url=repo_url,
                        task_a=t_a,
                        task_b=t_b,
                        overlap_duration_hours=max(0.0, overlap_hours),
                    )
                    repo_pairs.append(pair)

                    if len(repo_pairs) >= max_pairs_per_repo:
                        break
            if len(repo_pairs) >= max_pairs_per_repo:
                break
        pairs.extend(repo_pairs)

    return pairs


def _to_str_list(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, (list, tuple)):
        items = val
    elif hasattr(val, "tolist"):
        items = val.tolist()
    else:
        return []
    out: List[str] = []
    for item in items:
        s = clean_posix_path(str(item))
        if s:
            out.append(s)
    return out


def _normalize_primary_taxonomy(conflict_types: Any, label: int) -> str:
    if label == 0:
        return "clean"
    raw_list: List[str] = []
    if conflict_types is not None:
        if isinstance(conflict_types, (list, tuple)):
            raw_list = [str(x).strip().lower() for x in conflict_types if x]
        elif hasattr(conflict_types, "tolist"):
            raw_list = [str(x).strip().lower() for x in conflict_types.tolist() if x]
    if any(t in ("modify/delete", "modify_delete") for t in raw_list):
        return "modify_delete"
    if any(t in ("add/add", "add_add") for t in raw_list):
        return "add_add"
    if any(t in ("rename/rename", "rename/delete", "rename/add", "file location", "distinct types", "directory/file", "rename_other") for t in raw_list):
        return "rename_other"
    return "content"


def load_pairs_from_parquet(
    parquet_path: str | Path,
    snapshots_dir: Optional[str | Path] = None,
    only_valid_t0: bool = False,
) -> Tuple[List[ConcurrentTaskPair], Dict[str, List[str]], Dict[str, str], List[str]]:
    """Load ConcurrentTaskPair list, repo_file_trees, snapshot map, and primary taxonomy from Parquet."""
    df = pd.read_parquet(parquet_path)
    if "is_valid" in df.columns:
        df = df[df["is_valid"] == True]  # noqa: E712
    if "evaluable" in df.columns:
        df = df[df["evaluable"] == True]  # noqa: E712

    snap_by_repo: Dict[str, List[str]] = {}
    if snapshots_dir and Path(snapshots_dir).exists():
        for sp in sorted(Path(snapshots_dir).glob("*.json")):
            try:
                with open(sp, "r", encoding="utf-8") as f:
                    sd = json.load(f)
                rurl = str(sd.get("repo_url") or "")
                ft = sd.get("file_tree") or []
                if rurl and ft and rurl not in snap_by_repo:
                    snap_by_repo[rurl] = [clean_posix_path(x) for x in ft if clean_posix_path(x)]
            except Exception:
                continue

    pairs: List[ConcurrentTaskPair] = []
    repo_observed_files: Dict[str, Set[str]] = {}
    task_snapshot_map: Dict[str, str] = {}
    categories: List[str] = []

    fallback_t = pd.Timestamp("2026-01-01T00:00:00Z")

    for idx, row in enumerate(df.to_dict("records")):
        repo_url = str(row.get("repo_url") or "").strip()
        if not repo_url and row.get("repo"):
            repo_url = f"https://github.com/{row['repo']}"

        def _ts(val: Any, default: pd.Timestamp) -> pd.Timestamp:
            if val is None or pd.isna(val):
                return default
            return pd.to_datetime(val, utc=True)

        pr_open_a = _ts(row.get("pr_created_at_a"), fallback_t)
        pr_close_a = _ts(row.get("pr_closed_at_a"), pr_open_a + pd.Timedelta(hours=2))
        iss_t_a = _ts(row.get("issue_created_at_a"), pr_open_a)

        pr_open_b = _ts(row.get("pr_created_at_b"), pr_open_a + pd.Timedelta(minutes=30))
        pr_close_b = _ts(row.get("pr_closed_at_b"), pr_open_b + pd.Timedelta(hours=2))
        iss_t_b = _ts(row.get("issue_created_at_b"), pr_open_b)

        if only_valid_t0 and (iss_t_a > pr_open_a or iss_t_b > pr_open_b):
            continue

        title_a = str(row.get("issue_title_a") or row.get("pr_title_a") or "").strip()
        body_a = str(row.get("issue_body_a") or row.get("pr_body_a") or "").strip()
        title_b = str(row.get("issue_title_b") or row.get("pr_title_b") or "").strip()
        body_b = str(row.get("issue_body_b") or row.get("pr_body_b") or "").strip()

        if (not title_a and not body_a) or (not title_b and not body_b):
            continue

        mod_a = _to_str_list(row.get("modified_files_a"))
        mod_b = _to_str_list(row.get("modified_files_b"))
        conf_files = _to_str_list(row.get("conflict_files") if row.get("conflict_files") is not None else row.get("conflicted_files"))

        repo_observed_files.setdefault(repo_url, set()).update(mod_a)
        repo_observed_files[repo_url].update(mod_b)
        repo_observed_files[repo_url].update(conf_files)

        tid_a = str(row.get("task_id_a") or row.get("pr_id_a") or f"{repo_url}#PR_{row.get('pr_a', idx)}")
        tid_b = str(row.get("task_id_b") or row.get("pr_id_b") or f"{repo_url}#PR_{row.get('pr_b', idx)}")

        ta = TaskRecord(
            task_id=tid_a,
            repo_url=repo_url,
            issue_id=str(row.get("issue_id_a") or tid_a),
            issue_title=title_a,
            issue_body=body_a,
            issue_created_at=iss_t_a,
            pr_created_at=pr_open_a,
            pr_closed_at=pr_close_a,
            modified_files=mod_a or conf_files,
            agent_id=str(row["agent_a"]).strip() if row.get("agent_a") else None,
            head_sha=str(row["head_sha_a"]).strip() if row.get("head_sha_a") and not pd.isna(row.get("head_sha_a")) else None,
        )
        tb = TaskRecord(
            task_id=tid_b,
            repo_url=repo_url,
            issue_id=str(row.get("issue_id_b") or tid_b),
            issue_title=title_b,
            issue_body=body_b,
            issue_created_at=iss_t_b,
            pr_created_at=pr_open_b,
            pr_closed_at=pr_close_b,
            modified_files=mod_b or conf_files,
            agent_id=str(row["agent_b"]).strip() if row.get("agent_b") else None,
            head_sha=str(row["head_sha_b"]).strip() if row.get("head_sha_b") and not pd.isna(row.get("head_sha_b")) else None,
        )

        snap_p = row.get("snapshot_path")
        if snap_p and not pd.isna(snap_p):
            task_snapshot_map[tid_a] = str(snap_p)
            task_snapshot_map[tid_b] = str(snap_p)

        raw_lbl = row.get("is_conflict", row.get("label", 0))
        if isinstance(raw_lbl, str):
            lbl = 1 if raw_lbl.strip().upper() in ("1", "TRUE", "CONFLICT") else 0
        else:
            lbl = 1 if raw_lbl == 1 or raw_lbl is True else 0

        ov_h = row.get("overlap_duration_hours")
        if ov_h is None or pd.isna(ov_h):
            start_o = max(pr_open_a, pr_open_b)
            end_o = min(pr_close_a, pr_close_b)
            ov_h = max(0.0, (end_o - start_o).total_seconds() / 3600.0) if start_o <= end_o else 0.0

        pair = ConcurrentTaskPair(
            pair_id=str(row.get("pair_id") or f"{tid_a}_{tid_b}"),
            repo_url=repo_url,
            task_a=ta,
            task_b=tb,
            overlap_duration_hours=float(ov_h),
            base_commit=str(row["base_commit"]) if row.get("base_commit") and not pd.isna(row.get("base_commit")) else None,
            label=lbl,
            conflict_files=conf_files if lbl == 1 else [],
        )
        pairs.append(pair)
        categories.append(_normalize_primary_taxonomy(row.get("conflict_types"), lbl))

    repo_file_trees: Dict[str, List[str]] = {}
    for repo_url, obs in repo_observed_files.items():
        if repo_url in snap_by_repo and snap_by_repo[repo_url]:
            repo_file_trees[repo_url] = snap_by_repo[repo_url]
        else:
            repo_file_trees[repo_url] = sorted(obs)

    return pairs, repo_file_trees, task_snapshot_map, categories

