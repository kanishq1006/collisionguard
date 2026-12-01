#!/usr/bin/env python3
"""Checkpointed batch headless 3-way git merge-tree replay and pre-t0 snapshot extractor.

Reads candidate pairs from data/interim/candidate_pairs.parquet, groups by repository URL
to clone/fetch each repo once (bare blobless clone with timeout), executes
evaluate_merge_tree(), captures pre-t0 file trees and commit histories into
data/interim/repo_snapshots/, checkpoints progress to JSONL, and writes
data/processed/labeled_pairs.parquet.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from collisionguard.data.merge_replay import evaluate_merge_tree

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _safe_repo_slug(repo_url: str) -> str:
    slug = repo_url.replace("https://github.com/", "").strip("/")
    return re.sub(r"[^a-zA-Z0-9._-]+", "__", slug)


def _run_git(args: List[str], timeout: int = 60) -> subprocess.CompletedProcess:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.run(
        ["git", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        env=env,
        check=False,
    )


def ensure_bare_repo(repo_url: str, cache_dir: Path, timeout: int = 60) -> Tuple[Optional[Path], Optional[str]]:
    """Clone or reuse a bare blobless mirror of `repo_url` with bounded timeout."""
    slug = _safe_repo_slug(repo_url)
    repo_dir = cache_dir / f"{slug}.git"
    clone_url = repo_url if repo_url.endswith(".git") else f"{repo_url}.git"

    if (repo_dir / "HEAD").exists():
        return repo_dir, None

    if repo_dir.exists():
        # Clean incomplete clone directory
        import shutil

        shutil.rmtree(repo_dir, ignore_errors=True)

    try:
        proc = _run_git(
            ["-c", "credential.helper=", "-c", "core.askPass=", "clone", "--bare", "--filter=blob:none", clone_url, str(repo_dir)],
            timeout=timeout,
        )
        if proc.returncode != 0:
            err = (proc.stderr or "").strip().splitlines()[-1] if proc.stderr else f"rc={proc.returncode}"
            return None, f"clone_failed: {err}"
        return repo_dir, None
    except subprocess.TimeoutExpired:
        return None, "clone_timeout"
    except Exception as exc:
        return None, f"clone_error: {exc}"


def _commit_exists(repo_dir: Path, sha: Optional[str]) -> bool:
    if not sha or str(sha).lower() in ("none", "nan", ""):
        return False
    try:
        proc = _run_git(["-C", str(repo_dir), "cat-file", "-e", f"{sha}^{{commit}}"], timeout=45)
        return proc.returncode == 0
    except (subprocess.TimeoutExpired, Exception):
        return False


def ensure_pr_commit(
    repo_dir: Path,
    head_sha: Optional[str],
    pr_number: Optional[int],
    timeout: int = 60,
) -> Optional[str]:
    """Resolve and fetch PR head commit into the bare repository if needed."""
    sha_str = str(head_sha).strip() if head_sha and not pd.isna(head_sha) else ""
    if sha_str and _commit_exists(repo_dir, sha_str):
        return sha_str

    if pr_number is not None and not pd.isna(pr_number):
        pr_num = int(pr_number)
        ref_name = f"refs/pr/{pr_num}"
        try:
            check = _run_git(["-C", str(repo_dir), "rev-parse", "--verify", ref_name], timeout=30)
            if check.returncode == 0 and check.stdout.strip():
                return check.stdout.strip()

            fetch = _run_git(
                ["-C", str(repo_dir), "fetch", "--filter=blob:none", "origin", f"pull/{pr_num}/head:{ref_name}"],
                timeout=timeout,
            )
            if fetch.returncode == 0:
                rev = _run_git(["-C", str(repo_dir), "rev-parse", ref_name], timeout=30)
                if rev.returncode == 0 and rev.stdout.strip():
                    return rev.stdout.strip()
        except (subprocess.TimeoutExpired, Exception):
            logger.warning("Timed out fetching pull/%d/head in %s", pr_num, repo_dir)

    if sha_str:
        try:
            fetch_sha = _run_git(
                ["-C", str(repo_dir), "fetch", "--filter=blob:none", "origin", sha_str],
                timeout=timeout,
            )
            if fetch_sha.returncode == 0 and _commit_exists(repo_dir, sha_str):
                return sha_str
        except (subprocess.TimeoutExpired, Exception):
            pass

    return None


def extract_pre_t0_snapshot(
    repo_dir: Path,
    repo_url: str,
    base_sha: str,
    t0_iso: str,
    snapshot_dir: Path,
    timeout: int = 60,
) -> Optional[Path]:
    """Capture strict pre-t0 file tree and up to 500 commits before t0 into JSON cache."""
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    slug = _safe_repo_slug(repo_url)
    short_base = base_sha[:12] if base_sha else "head"
    snap_key = f"{slug}__{short_base}"
    snap_path = snapshot_dir / f"{snap_key}.json"
    if snap_path.exists():
        return snap_path

    # Resolve commit strictly before t0 if available, otherwise fall back to base_sha
    tree_ref = base_sha
    if t0_iso:
        try:
            rev = _run_git(
                ["-C", str(repo_dir), "rev-list", "-n", "1", f"--before={t0_iso}", "HEAD"],
                timeout=20,
            )
            if rev.returncode == 0 and rev.stdout.strip():
                tree_ref = rev.stdout.strip()
        except subprocess.TimeoutExpired:
            pass

    # 1. Repository file tree at snapshot ref
    file_tree: List[str] = []
    try:
        ls_proc = _run_git(["-C", str(repo_dir), "ls-tree", "-r", "--name-only", tree_ref], timeout=timeout)
        if ls_proc.returncode == 0:
            file_tree = [line.strip() for line in ls_proc.stdout.splitlines() if line.strip()]
    except subprocess.TimeoutExpired:
        logger.warning("ls-tree timed out for %s (%s)", repo_url, tree_ref)

    # 2. Pre-t0 commit history (up to 500 commits before t0)
    commits: List[Dict[str, Any]] = []
    log_cmd = ["-C", str(repo_dir), "log", "--name-only", "--format=COMMIT:%H|%cI", "-n", "500"]
    if t0_iso:
        log_cmd.append(f"--before={t0_iso}")
    log_cmd.append(tree_ref or "HEAD")

    try:
        log_proc = _run_git(log_cmd, timeout=timeout)
        if log_proc.returncode == 0:
            cur_sha = None
            cur_ts = None
            cur_files: List[str] = []
            for raw_line in log_proc.stdout.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("COMMIT:"):
                    if cur_sha is not None:
                        commits.append({"commit_sha": cur_sha, "committed_at": cur_ts, "files": cur_files})
                    header = line[len("COMMIT:") :]
                    parts = header.split("|", 1)
                    cur_sha = parts[0]
                    cur_ts = parts[1] if len(parts) > 1 else ""
                    cur_files = []
                else:
                    cur_files.append(line.replace("\\", "/").lstrip("/"))
            if cur_sha is not None:
                commits.append({"commit_sha": cur_sha, "committed_at": cur_ts, "files": cur_files})
    except subprocess.TimeoutExpired:
        logger.warning("git log timed out for %s (%s)", repo_url, tree_ref)

    payload = {
        "repo_url": repo_url,
        "base_sha": base_sha,
        "snapshot_ref": tree_ref,
        "t0_iso": t0_iso,
        "file_tree": file_tree,
        "commits": commits,
    }
    with open(snap_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return snap_path


def load_checkpoint(checkpoint_path: Path) -> Dict[str, Dict[str, Any]]:
    """Load completed pair records from JSONL checkpoint."""
    completed: Dict[str, Dict[str, Any]] = {}
    if not checkpoint_path.exists():
        return completed
    with open(checkpoint_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                pid = str(rec.get("pair_id") or "")
                if pid:
                    completed[pid] = rec
            except json.JSONDecodeError:
                continue
    return completed


def load_seed_pair_keys(seed_file: Optional[Path]) -> Set[Tuple[str, int, int]]:
    """Load (repo_lower, min_pr, max_pr) keys from data/seed_pairs.json to avoid duplicate replay."""
    keys: Set[Tuple[str, int, int]] = set()
    if not seed_file or not seed_file.exists():
        return keys
    with open(seed_file, "r", encoding="utf-8") as f:
        records = json.load(f)
    for r in records:
        repo = str(r.get("repo") or "").lower()
        if repo and r.get("pr_a") is not None and r.get("pr_b") is not None:
            pa, pb = int(r["pr_a"]), int(r["pr_b"])
            keys.add((repo, min(pa, pb), max(pa, pb)))
    return keys


def _process_repo_batch(
    repo_url: str,
    repo_rows: List[Dict[str, Any]],
    cache_dir: Path,
    snapshot_dir: Path,
    timeout: int,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Clone bare repo once, replay all pending pairs, extract pre-t0 snapshots, then delete bare clone."""
    slug = _safe_repo_slug(repo_url)
    expected_clone_dir = cache_dir / f"{slug}.git"
    records: List[Dict[str, Any]] = []
    try:
        repo_dir, clone_err = ensure_bare_repo(repo_url, cache_dir, timeout=timeout)
        for row in repo_rows:
            pid = str(row["pair_id"])
            if repo_dir is None:
                rec = {
                    "pair_id": pid,
                    "repo_url": repo_url,
                    "is_valid": False,
                    "label": -1,
                    "base_commit": None,
                    "conflict_files": [],
                    "conflict_types": [],
                    "has_manifest_conflict": False,
                    "drop_reason": clone_err or "clone_failed",
                    "snapshot_path": None,
                }
            else:
                ref_a = ensure_pr_commit(repo_dir, row.get("head_sha_a"), row.get("pr_number_a"), timeout=timeout)
                ref_b = ensure_pr_commit(repo_dir, row.get("head_sha_b"), row.get("pr_number_b"), timeout=timeout)

                if not ref_a or not ref_b:
                    rec = {
                        "pair_id": pid,
                        "repo_url": repo_url,
                        "is_valid": False,
                        "label": -1,
                        "base_commit": None,
                        "conflict_files": [],
                        "conflict_types": [],
                        "has_manifest_conflict": False,
                        "drop_reason": "missing_pr_refs",
                        "snapshot_path": None,
                    }
                else:
                    try:
                        replay_res = evaluate_merge_tree(repo_dir, ref_a, ref_b)
                        snap_path = None
                        if replay_res.is_valid and replay_res.base_commit:
                            t0_candidates = [
                                str(t)
                                for t in (row.get("issue_created_at_a"), row.get("issue_created_at_b"))
                                if t is not None and not pd.isna(t)
                            ]
                            t0_iso = min(t0_candidates) if t0_candidates else ""
                            snap = extract_pre_t0_snapshot(
                                repo_dir=repo_dir,
                                repo_url=repo_url,
                                base_sha=replay_res.base_commit,
                                t0_iso=t0_iso,
                                snapshot_dir=snapshot_dir,
                                timeout=timeout,
                            )
                            snap_path = str(snap) if snap else None

                        rec = {
                            "pair_id": pid,
                            "repo_url": repo_url,
                            "is_valid": bool(replay_res.is_valid),
                            "label": int(replay_res.label),
                            "base_commit": replay_res.base_commit,
                            "conflict_files": replay_res.conflicting_files,
                            "conflict_types": replay_res.conflict_types,
                            "has_manifest_conflict": bool(replay_res.has_manifest_conflict),
                            "drop_reason": replay_res.drop_reason or replay_res.error_message,
                            "snapshot_path": snap_path,
                        }
                    except Exception as exc:
                        rec = {
                            "pair_id": pid,
                            "repo_url": repo_url,
                            "is_valid": False,
                            "label": -1,
                            "base_commit": None,
                            "conflict_files": [],
                            "conflict_types": [],
                            "has_manifest_conflict": False,
                            "drop_reason": f"replay_error: {exc}",
                            "snapshot_path": None,
                        }
            records.append(rec)
    finally:
        # Delete temporary bare clone immediately so disk usage stays bounded
        if expected_clone_dir.exists():
            shutil.rmtree(expected_clone_dir, ignore_errors=True)
    return repo_url, records


def main() -> None:
    parser = argparse.ArgumentParser(description="Checkpointed batch git merge-tree replay runner.")
    parser.add_argument("--input", type=str, default="data/interim/candidate_pairs.parquet", help="Candidate pairs parquet")
    parser.add_argument("--checkpoint-path", type=str, default="data/interim/replay_checkpoint.jsonl", help="JSONL checkpoint file")
    parser.add_argument("--output", type=str, default="data/processed/labeled_pairs.parquet", help="Output labeled pairs parquet")
    parser.add_argument("--repo-cache-dir", type=str, default="data/interim/repo_cache", help="Bare repository cache directory")
    parser.add_argument("--snapshot-dir", type=str, default="data/interim/repo_snapshots", help="Pre-t0 snapshot cache directory")
    parser.add_argument("--seed-file", type=str, default="data/seed_pairs.json", help="Seed pairs JSON for --skip-existing")
    parser.add_argument("--skip-existing", action="store_true", help="Skip pairs already in checkpoint or seed_pairs.json")
    parser.add_argument("--limit", type=int, default=0, help="Max new pairs to replay in this run (0 = no limit)")
    parser.add_argument("--timeout", type=int, default=60, help="Git clone/fetch timeout in seconds")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent repository replay workers (default: 1)")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Candidate pairs file not found: {input_path}")

    df_pairs = pd.read_parquet(input_path)
    checkpoint_path = Path(args.checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.repo_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    snapshot_dir = Path(args.snapshot_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    completed_map = load_checkpoint(checkpoint_path)
    seed_keys = load_seed_pair_keys(Path(args.seed_file) if args.skip_existing else None)

    logger.info(
        "Loaded %d candidate pairs (%d already in checkpoint, %d seed keys).",
        len(df_pairs),
        len(completed_map),
        len(seed_keys),
    )

    # Filter pairs to replay
    pending_rows: List[Dict[str, Any]] = []
    for row in df_pairs.to_dict("records"):
        pid = str(row["pair_id"])
        if pid in completed_map:
            continue
        if args.skip_existing and seed_keys:
            repo_lower = str(row.get("repo") or "").lower()
            pa = row.get("pr_number_a")
            pb = row.get("pr_number_b")
            if pa is not None and pb is not None and not pd.isna(pa) and not pd.isna(pb):
                key = (repo_lower, min(int(pa), int(pb)), max(int(pa), int(pb)))
                if key in seed_keys:
                    continue
        pending_rows.append(row)

    if args.limit > 0:
        pending_rows = pending_rows[: args.limit]

    logger.info("Replaying %d pending pairs grouped by repository...", len(pending_rows))

    # Group pending pairs by repo_url so each repository is cloned/fetched once
    by_repo: Dict[str, List[Dict[str, Any]]] = {}
    for row in pending_rows:
        by_repo.setdefault(str(row["repo_url"]), []).append(row)

    newly_processed = 0
    valid_count = 0
    conflict_count = 0
    dropped_count = 0
    total_repos = len(by_repo)
    start_time = time.monotonic()

    def _record_repo_results(repo_idx: int, repo_url: str, recs: List[Dict[str, Any]], ckpt_f: Any) -> None:
        nonlocal newly_processed, valid_count, conflict_count, dropped_count
        for rec in recs:
            ckpt_f.write(json.dumps(rec) + "\n")
            completed_map[str(rec["pair_id"])] = rec
            newly_processed += 1
            if rec["is_valid"]:
                valid_count += 1
                if rec["label"] == 1:
                    conflict_count += 1
            else:
                dropped_count += 1
        ckpt_f.flush()
        if repo_idx % 25 == 0 or repo_idx == total_repos:
            elapsed = time.monotonic() - start_time
            msg = (
                f"PROGRESS [{repo_idx}/{total_repos} repos]: "
                f"valid={valid_count}, dropped={dropped_count}, "
                f"conflicts={conflict_count}, elapsed={elapsed:.1f}s"
            )
            logger.info(msg)
            print(msg, flush=True)

    with open(checkpoint_path, "a", encoding="utf-8") as ckpt_f:
        if args.workers <= 1:
            for repo_idx, (repo_url, repo_rows) in enumerate(by_repo.items(), start=1):
                logger.info("[%d/%d] Processing %d pair(s) in %s", repo_idx, total_repos, len(repo_rows), repo_url)
                _, recs = _process_repo_batch(repo_url, repo_rows, cache_dir, snapshot_dir, args.timeout)
                _record_repo_results(repo_idx, repo_url, recs, ckpt_f)
        else:
            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                futures = {
                    pool.submit(_process_repo_batch, repo_url, repo_rows, cache_dir, snapshot_dir, args.timeout): repo_url
                    for repo_url, repo_rows in by_repo.items()
                }
                for repo_idx, fut in enumerate(as_completed(futures), start=1):
                    r_url = futures[fut]
                    try:
                        repo_url, recs = fut.result()
                    except Exception as exc:
                        logger.warning("Repo worker failed for %s: %s", r_url, exc)
                        repo_url = r_url
                        recs = [
                            {
                                "pair_id": str(row["pair_id"]),
                                "repo_url": r_url,
                                "is_valid": False,
                                "label": -1,
                                "base_commit": None,
                                "conflict_files": [],
                                "conflict_types": [],
                                "has_manifest_conflict": False,
                                "drop_reason": f"worker_error: {exc}",
                                "snapshot_path": None,
                            }
                            for row in by_repo[r_url]
                        ]
                    _record_repo_results(repo_idx, repo_url, recs, ckpt_f)

    # Merge completed replay results with candidate_pairs metadata and write labeled_pairs.parquet
    if completed_map:
        ckpt_df = pd.DataFrame(list(completed_map.values()))
        merged = df_pairs.merge(
            ckpt_df[
                [
                    "pair_id",
                    "is_valid",
                    "label",
                    "base_commit",
                    "conflict_files",
                    "conflict_types",
                    "has_manifest_conflict",
                    "drop_reason",
                    "snapshot_path",
                ]
            ],
            on="pair_id",
            how="inner",
        )
        merged.to_parquet(out_path, index=False)
        logger.info("Wrote %d replayed pairs (%d valid) to %s", len(merged), int(merged["is_valid"].sum()), out_path)

    print("\n" + "=" * 78)
    print("CHECKPOINTED MERGE-TREE REPLAY SUMMARY")
    print("=" * 78)
    print(f"Newly replayed pairs in run : {newly_processed}")
    print(f"  - Valid replayed pairs    : {valid_count}")
    print(f"  - Conflicting pairs       : {conflict_count}")
    print(f"  - Clean pairs             : {valid_count - conflict_count}")
    print(f"  - Dropped pairs           : {newly_processed - valid_count}")
    print(f"Total pairs in checkpoint   : {len(completed_map)}")
    print(f"Output Parquet              : {out_path}")
    print("=" * 78 + "\n")


if __name__ == "__main__":
    main()
