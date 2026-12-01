#!/usr/bin/env python3
"""Ingest real AIDev (hao-li/AIDev) tables, extract valid TaskRecords & concurrent pairs,
and enrich local Xu et al. seed pairs with genuine pre-t0 fields.

Outputs:
  - data/interim/tasks.parquet
  - data/interim/candidate_pairs.parquet
  - data/interim/seed_pairs_enriched.parquet (if data/seed_pairs.json exists)
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import duckdb
from huggingface_hub import HfFileSystem, hf_hub_download
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from collisionguard.data.dataset import (
    TaskRecord,
    build_concurrent_pairs,
    clean_posix_path,
    sanitize_task_record,
)
from collisionguard.data.ingestion import (
    create_duckdb_session,
    stream_linked_task_records,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_TABLES = [
    "repository.parquet",
    "pull_request.parquet",
    "issue.parquet",
    "related_issue.parquet",
    "pr_commits.parquet",
]


def ensure_raw_aidev_tables(
    raw_dir: Path,
    full_commit_details: bool = False,
    target_pr_ids: Optional[Set[int]] = None,
) -> Dict[str, Path]:
    """Ensure required AIDev Parquet tables exist in `raw_dir`, downloading if absent."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    for fname in BASE_TABLES:
        fpath = raw_dir / fname
        if not fpath.exists():
            logger.info("Downloading %s from hao-li/AIDev into %s...", fname, raw_dir)
            hf_hub_download(
                repo_id="hao-li/AIDev",
                filename=fname,
                repo_type="dataset",
                local_dir=str(raw_dir),
            )
        paths[fname] = fpath

    details_path = raw_dir / "pr_commit_details.parquet"
    if details_path.exists():
        paths["pr_commit_details.parquet"] = details_path
        return paths

    if full_commit_details:
        logger.info("Downloading full pr_commit_details.parquet (~11.9 GB)...")
        hf_hub_download(
            repo_id="hao-li/AIDev",
            filename="pr_commit_details.parquet",
            repo_type="dataset",
            local_dir=str(raw_dir),
        )
        paths["pr_commit_details.parquet"] = details_path
        return paths

    # Stream only (pr_id, sha, filename) column chunks via HfFileSystem to avoid downloading ~11.6 GB of patch diffs.
    logger.info("Streaming column-projected pr_commit_details (pr_id, sha, filename) from hao-li/AIDev...")
    fs = HfFileSystem()
    filter_ids = pa.array(sorted(target_pr_ids), type=pa.int64()) if target_pr_ids else None
    tables: List[pa.Table] = []

    with fs.open("datasets/hao-li/AIDev/pr_commit_details.parquet", "rb") as remote_f:
        pf = pq.ParquetFile(remote_f)
        n_groups = pf.metadata.num_row_groups
        for rg in range(n_groups):
            tbl = pf.read_row_group(rg, columns=["pr_id", "sha", "filename"])
            if filter_ids is not None:
                import pyarrow.compute as pc

                mask = pc.is_in(tbl["pr_id"], value_set=filter_ids)
                tbl = tbl.filter(mask)
            if tbl.num_rows > 0:
                tables.append(tbl)
            if (rg + 1) % 15 == 0 or (rg + 1) == n_groups:
                logger.info("Processed pr_commit_details row group %d/%d", rg + 1, n_groups)

    if tables:
        combined = pa.concat_tables(tables)
    else:
        combined = pa.table(
            {
                "pr_id": pa.array([], type=pa.int64()),
                "sha": pa.array([], type=pa.string()),
                "filename": pa.array([], type=pa.string()),
            }
        )
    pq.write_table(combined, details_path)
    logger.info("Saved projected pr_commit_details.parquet (%d rows) to %s", combined.num_rows, details_path)
    paths["pr_commit_details.parquet"] = details_path
    return paths


def collect_target_pr_ids(
    conn: duckdb.DuckDBPyConnection,
    raw_dir: Path,
    seed_file: Optional[Path],
) -> Set[int]:
    """Identify linked PR IDs and seed PR IDs so pr_commit_details projection stays compact."""
    pr_path = str(raw_dir / "pull_request.parquet")
    rel_path = str(raw_dir / "related_issue.parquet")

    linked_rows = conn.execute(
        "SELECT DISTINCT rel.pr_id FROM read_parquet(?) rel",
        [rel_path],
    ).fetchall()
    pr_ids: Set[int] = {int(r[0]) for r in linked_rows if r[0] is not None}

    if seed_file and seed_file.exists():
        with open(seed_file, "r", encoding="utf-8") as f:
            seed_records = json.load(f)
        seed_keys = set()
        for r in seed_records:
            repo = str(r.get("repo") or "").lower()
            if repo:
                seed_keys.add((repo, int(r["pr_a"])))
                seed_keys.add((repo, int(r["pr_b"])))

        all_prs = conn.execute(
            """
            SELECT
                id,
                LOWER(REGEXP_REPLACE(repo_url, '^https://api\\.github\\.com/repos/', '')) AS repo,
                number
            FROM read_parquet(?)
            """,
            [pr_path],
        ).fetchall()
        for pid, repo, num in all_prs:
            if (repo, int(num)) in seed_keys:
                pr_ids.add(int(pid))

    logger.info("Identified %d target PR IDs (linked issues + seed pairs).", len(pr_ids))
    return pr_ids


def enrich_seed_pairs(
    conn: duckdb.DuckDBPyConnection,
    seed_file: Path,
    tables: Dict[str, Path],
    output_path: Path,
) -> Dict[str, int]:
    """Join real AIDev PR, issue, commit SHA, and modified file fields onto data/seed_pairs.json."""
    with open(seed_file, "r", encoding="utf-8") as f:
        raw_seed = json.load(f)

    seed_df = pd.DataFrame(raw_seed)
    seed_df["repo_lower"] = seed_df["repo"].astype(str).str.lower()
    conn.register("seed_df_view", seed_df)

    pr_path = str(tables["pull_request.parquet"])
    rel_path = str(tables["related_issue.parquet"])
    iss_path = str(tables["issue.parquet"])
    commits_path = str(tables["pr_commits.parquet"])
    details_path = str(tables["pr_commit_details.parquet"])

    query = """
    WITH seed_pr_keys AS (
        SELECT DISTINCT repo_lower, pr_a AS pr_number FROM seed_df_view
        UNION
        SELECT DISTINCT repo_lower, pr_b AS pr_number FROM seed_df_view
    ),
    pr_norm AS (
        SELECT
            p.id AS pr_id,
            p.number AS pr_number,
            LOWER(REGEXP_REPLACE(p.repo_url, '^https://api\\.github\\.com/repos/', '')) AS repo_lower,
            REGEXP_REPLACE(p.repo_url, '^https://api\\.github\\.com/repos/', 'https://github.com/') AS repo_url_norm,
            p.title AS pr_title,
            p.body AS pr_body,
            p.agent AS agent_id,
            TRY_CAST(p.created_at AS TIMESTAMPTZ) AS pr_created_at,
            TRY_CAST(p.closed_at AS TIMESTAMPTZ) AS closed_at,
            TRY_CAST(p.merged_at AS TIMESTAMPTZ) AS merged_at,
            COALESCE(TRY_CAST(p.closed_at AS TIMESTAMPTZ), TRY_CAST(p.merged_at AS TIMESTAMPTZ), TRY_CAST(p.created_at AS TIMESTAMPTZ)) AS pr_closed_at
        FROM read_parquet(?) p
        JOIN seed_pr_keys sk
          ON LOWER(REGEXP_REPLACE(p.repo_url, '^https://api\\.github\\.com/repos/', '')) = sk.repo_lower
         AND p.number = sk.pr_number
        QUALIFY ROW_NUMBER() OVER (PARTITION BY LOWER(REGEXP_REPLACE(p.repo_url, '^https://api\\.github\\.com/repos/', '')), p.number ORDER BY p.id ASC) = 1
    ),
    target_ids AS (
        SELECT DISTINCT pr_id FROM pr_norm
    ),
    pr_issues AS (
        SELECT
            rel.pr_id,
            iss.id AS issue_id,
            iss.title AS issue_title,
            iss.body AS issue_body,
            TRY_CAST(iss.created_at AS TIMESTAMPTZ) AS issue_created_at
        FROM read_parquet(?) rel
        JOIN target_ids t ON rel.pr_id = t.pr_id
        JOIN read_parquet(?) iss ON rel.issue_id = iss.id
        QUALIFY ROW_NUMBER() OVER (PARTITION BY rel.pr_id ORDER BY TRY_CAST(iss.created_at AS TIMESTAMPTZ) ASC, iss.id ASC) = 1
    ),
    pr_shas AS (
        SELECT pc.pr_id, ANY_VALUE(pc.sha) AS head_sha
        FROM read_parquet(?) pc
        JOIN target_ids t ON pc.pr_id = t.pr_id
        WHERE pc.sha IS NOT NULL
        GROUP BY pc.pr_id
    ),
    pr_mods AS (
        SELECT
            pcd.pr_id,
            LIST(DISTINCT LTRIM(REPLACE(TRIM(pcd.filename), '\\', '/'), '/'))
                FILTER (WHERE pcd.filename IS NOT NULL AND TRIM(pcd.filename) <> '') AS modified_files
        FROM read_parquet(?) pcd
        JOIN target_ids t ON pcd.pr_id = t.pr_id
        GROUP BY pcd.pr_id
    ),
    pr_enriched AS (
        SELECT
            p.*,
            i.issue_id,
            i.issue_title,
            i.issue_body,
            i.issue_created_at,
            s.head_sha,
            COALESCE(m.modified_files, []::VARCHAR[]) AS modified_files
        FROM pr_norm p
        LEFT JOIN pr_issues i ON p.pr_id = i.pr_id
        LEFT JOIN pr_shas s ON p.pr_id = s.pr_id
        LEFT JOIN pr_mods m ON p.pr_id = m.pr_id
    )
    SELECT
        s.pair_id,
        s.index,
        s.repo,
        s.repo_url,
        s.stratum,
        s.agent_a,
        s.agent_b,
        s.is_cross_agent,
        s.pr_a,
        s.pr_b,
        s.label,
        s.is_conflict,
        s.evaluable,
        s.n_conflicted_files,
        s.conflicted_files,
        s.conflict_types,
        pa.pr_id AS pr_id_a,
        pa.head_sha AS head_sha_a,
        pa.pr_created_at AS pr_created_at_a,
        pa.pr_closed_at AS pr_closed_at_a,
        pa.merged_at AS merged_at_a,
        pa.closed_at AS closed_at_a,
        pa.pr_title AS pr_title_a,
        pa.pr_body AS pr_body_a,
        pa.issue_id AS issue_id_a,
        pa.issue_title AS issue_title_a,
        pa.issue_body AS issue_body_a,
        pa.issue_created_at AS issue_created_at_a,
        COALESCE(pa.modified_files, []::VARCHAR[]) AS modified_files_a,
        pb.pr_id AS pr_id_b,
        pb.head_sha AS head_sha_b,
        pb.pr_created_at AS pr_created_at_b,
        pb.pr_closed_at AS pr_closed_at_b,
        pb.merged_at AS merged_at_b,
        pb.closed_at AS closed_at_b,
        pb.pr_title AS pr_title_b,
        pb.pr_body AS pr_body_b,
        pb.issue_id AS issue_id_b,
        pb.issue_title AS issue_title_b,
        pb.issue_body AS issue_body_b,
        pb.issue_created_at AS issue_created_at_b,
        COALESCE(pb.modified_files, []::VARCHAR[]) AS modified_files_b,
        (pa.pr_id IS NOT NULL AND pb.pr_id IS NOT NULL) AS matched_both_prs,
        (pa.issue_id IS NOT NULL AND pb.issue_id IS NOT NULL) AS matched_both_issues,
        (
            pa.issue_created_at IS NOT NULL AND pa.pr_created_at IS NOT NULL AND pa.issue_created_at <= pa.pr_created_at
            AND pb.issue_created_at IS NOT NULL AND pb.pr_created_at IS NOT NULL AND pb.issue_created_at <= pb.pr_created_at
        ) AS valid_t0_both
    FROM seed_df_view s
    LEFT JOIN pr_enriched pa ON s.repo_lower = pa.repo_lower AND s.pr_a = pa.pr_number
    LEFT JOIN pr_enriched pb ON s.repo_lower = pb.repo_lower AND s.pr_b = pb.pr_number
    ORDER BY s.index ASC
    """

    enriched_df = conn.execute(
        query,
        [pr_path, rel_path, iss_path, commits_path, details_path],
    ).fetchdf()

    enriched_df.to_parquet(output_path, index=False)

    eval_df = enriched_df[enriched_df["evaluable"] == True]  # noqa: E712
    def _nonempty(v: Any) -> bool:
        if v is None or v is pd.NA:
            return False
        return len(v) > 0

    stats = {
        "total_seed": int(len(enriched_df)),
        "evaluable_seed": int(len(eval_df)),
        "matched_both_prs_all": int(enriched_df["matched_both_prs"].sum()),
        "matched_both_prs_eval": int(eval_df["matched_both_prs"].sum()),
        "matched_both_issues_eval": int(eval_df["matched_both_issues"].sum()),
        "valid_t0_both_eval": int(eval_df["valid_t0_both"].sum()),
        "modified_files_both_eval": int(
            eval_df.apply(
                lambda r: _nonempty(r["modified_files_a"]) and _nonempty(r["modified_files_b"]),
                axis=1,
            ).sum()
        ),
    }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest real hao-li/AIDev dataset tables into interim Parquets.")
    parser.add_argument("--local-raw-dir", type=str, default="data/raw/aidev", help="Directory containing/caching raw AIDev parquet files")
    parser.add_argument("--output-dir", type=str, default="data/interim", help="Interim output directory")
    parser.add_argument("--seed-file", type=str, default="data/seed_pairs.json", help="Optional seed pairs JSON to enrich")
    parser.add_argument("--max-pairs-per-repo", type=int, default=30, help="Maximum concurrent candidate pairs per repository")
    parser.add_argument("--full-commit-details", action="store_true", help="Download full 11.9GB pr_commit_details.parquet instead of column-projected streaming")
    args = parser.parse_args()

    raw_dir = Path(args.local_raw_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_path = Path(args.seed_file) if args.seed_file else None

    conn = create_duckdb_session(memory_limit="2GB")

    # Download base tables first so we can identify target PR IDs for column-projected pr_commit_details streaming
    raw_dir.mkdir(parents=True, exist_ok=True)
    for fname in BASE_TABLES:
        fpath = raw_dir / fname
        if not fpath.exists():
            logger.info("Downloading %s from hao-li/AIDev into %s...", fname, raw_dir)
            hf_hub_download(
                repo_id="hao-li/AIDev",
                filename=fname,
                repo_type="dataset",
                local_dir=str(raw_dir),
            )

    target_pr_ids = None
    if not (raw_dir / "pr_commit_details.parquet").exists() and not args.full_commit_details:
        target_pr_ids = collect_target_pr_ids(conn, raw_dir, seed_path)

    tables = ensure_raw_aidev_tables(
        raw_dir,
        full_commit_details=args.full_commit_details,
        target_pr_ids=target_pr_ids,
    )

    # Corpus diagnostics from pull_request.parquet
    total_prs, total_repos = conn.execute(
        """
        SELECT COUNT(*), COUNT(DISTINCT REGEXP_REPLACE(repo_url, '^https://api\\.github\\.com/repos/', 'https://github.com/'))
        FROM read_parquet(?)
        """,
        [str(tables["pull_request.parquet"])],
    ).fetchone()

    # Stream linked TaskRecords enforcing T_issue <= T_open
    logger.info("Streaming linked TaskRecords from AIDev tables...")
    task_records: List[TaskRecord] = []
    task_rows_for_parquet: List[Dict[str, Any]] = []
    pr_number_by_task: Dict[str, Optional[int]] = {}

    for chunk in stream_linked_task_records(
        pr_parquet_path=tables["pull_request.parquet"],
        issue_parquet_path=tables["issue.parquet"],
        related_issue_parquet_path=tables["related_issue.parquet"],
        batch_size=5000,
        conn=conn,
        pr_commits_parquet_path=tables["pr_commits.parquet"],
        pr_commit_details_parquet_path=tables["pr_commit_details.parquet"],
    ):
        for row in chunk.to_dict("records"):
            mod_files = row.get("modified_files")
            if mod_files is None:
                mod_list = []
            elif isinstance(mod_files, list):
                mod_list = mod_files
            else:
                mod_list = list(mod_files)

            raw_dict = {
                "pr_id": row["pr_id"],
                "repo_url": row["repo_url"],
                "head_sha": row.get("head_sha"),
                "base_sha": row.get("base_sha"),
                "agent_id": row.get("agent_id"),
                "issue_id": row["issue_id"],
                "issue_title": row.get("issue_title"),
                "issue_body": row.get("issue_body"),
                "issue_created_at": row.get("issue_created_at"),
                "pr_created_at": row.get("pr_created_at"),
                "pr_closed_at": row.get("pr_closed_at"),
                "merged_at": row.get("merged_at"),
                "closed_at": row.get("closed_at"),
                "modified_files": mod_list,
            }
            rec = sanitize_task_record(raw_dict)
            if rec is None:
                continue

            pr_num = int(row["pr_number"]) if row.get("pr_number") is not None and not pd.isna(row.get("pr_number")) else None
            pr_number_by_task[rec.task_id] = pr_num
            task_records.append(rec)
            task_rows_for_parquet.append(
                {
                    "task_id": rec.task_id,
                    "pr_number": pr_num,
                    "repo_url": rec.repo_url,
                    "repo": rec.repo_url.replace("https://github.com/", ""),
                    "agent_id": rec.agent_id,
                    "base_sha": rec.base_sha,
                    "head_sha": rec.head_sha,
                    "issue_id": rec.issue_id,
                    "issue_title": rec.issue_title,
                    "issue_body": rec.issue_body,
                    "issue_created_at": rec.issue_created_at,
                    "pr_created_at": rec.pr_created_at,
                    "pr_closed_at": rec.pr_closed_at,
                    "merged_at": rec.merged_at,
                    "closed_at": rec.closed_at,
                    "modified_files": rec.modified_files,
                }
            )

    tasks_df = pd.DataFrame(task_rows_for_parquet)
    tasks_out = out_dir / "tasks.parquet"
    tasks_df.to_parquet(tasks_out, index=False)
    logger.info("Wrote %d sanitized TaskRecords to %s", len(tasks_df), tasks_out)

    # Extract co-active pairs capped at max_pairs_per_repo
    concurrent_pairs = build_concurrent_pairs(task_records, max_pairs_per_repo=args.max_pairs_per_repo)
    pair_rows: List[Dict[str, Any]] = []
    same_agent_count = 0
    cross_agent_count = 0

    for p in concurrent_pairs:
        ag_a = p.task_a.agent_id or "unknown"
        ag_b = p.task_b.agent_id or "unknown"
        is_cross = ag_a != ag_b
        if is_cross:
            cross_agent_count += 1
        else:
            same_agent_count += 1

        pair_rows.append(
            {
                "pair_id": p.pair_id,
                "repo_url": p.repo_url,
                "repo": p.repo_url.replace("https://github.com/", ""),
                "task_id_a": p.task_a.task_id,
                "task_id_b": p.task_b.task_id,
                "pr_number_a": pr_number_by_task.get(p.task_a.task_id),
                "pr_number_b": pr_number_by_task.get(p.task_b.task_id),
                "agent_a": ag_a,
                "agent_b": ag_b,
                "is_cross_agent": is_cross,
                "head_sha_a": p.task_a.head_sha,
                "head_sha_b": p.task_b.head_sha,
                "issue_id_a": p.task_a.issue_id,
                "issue_id_b": p.task_b.issue_id,
                "issue_title_a": p.task_a.issue_title,
                "issue_title_b": p.task_b.issue_title,
                "issue_body_a": p.task_a.issue_body,
                "issue_body_b": p.task_b.issue_body,
                "issue_created_at_a": p.task_a.issue_created_at,
                "issue_created_at_b": p.task_b.issue_created_at,
                "pr_created_at_a": p.task_a.pr_created_at,
                "pr_created_at_b": p.task_b.pr_created_at,
                "pr_closed_at_a": p.task_a.pr_closed_at,
                "pr_closed_at_b": p.task_b.pr_closed_at,
                "modified_files_a": p.task_a.modified_files,
                "modified_files_b": p.task_b.modified_files,
                "overlap_duration_hours": p.overlap_duration_hours,
            }
        )

    pairs_df = pd.DataFrame(pair_rows)
    pairs_out = out_dir / "candidate_pairs.parquet"
    pairs_df.to_parquet(pairs_out, index=False)
    logger.info("Wrote %d co-active candidate pairs to %s", len(pairs_df), pairs_out)

    unique_pair_repos = int(pairs_df["repo_url"].nunique()) if not pairs_df.empty else 0

    seed_stats = None
    if seed_path and seed_path.exists():
        seed_out = out_dir / "seed_pairs_enriched.parquet"
        seed_stats = enrich_seed_pairs(conn, seed_path, tables, seed_out)
        logger.info("Saved enriched seed pairs to %s", seed_out)

    print("\n" + "=" * 78)
    print("AIDEV INGESTION & SEED ENRICHMENT DIAGNOSTICS")
    print("=" * 78)
    print(f"Total PRs in raw corpus         : {total_prs:,}")
    print(f"Unique repositories in corpus   : {total_repos:,}")
    print(f"Valid tasks (T_issue <= T_open) : {len(task_records):,}")
    print(f"Total co-active candidate pairs : {len(pairs_df):,} (max {args.max_pairs_per_repo}/repo)")
    print(f"Unique repos in candidate pairs : {unique_pair_repos:,}")
    print(f"  - Same-agent pairs            : {same_agent_count:,}")
    print(f"  - Cross-agent pairs           : {cross_agent_count:,}")
    if seed_stats:
        print("-" * 78)
        print("SEED PAIRS ENRICHMENT (data/seed_pairs.json):")
        print(f"  - Total seed records          : {seed_stats['total_seed']}")
        print(f"  - Evaluable seed pairs        : {seed_stats['evaluable_seed']}")
        print(f"  - Matched both PRs (all)      : {seed_stats['matched_both_prs_all']}")
        print(f"  - Matched both PRs (eval)     : {seed_stats['matched_both_prs_eval']}")
        print(f"  - Matched both issues (eval)  : {seed_stats['matched_both_issues_eval']}")
        print(f"  - Valid T_issue <= T_open     : {seed_stats['valid_t0_both_eval']}")
        print(f"  - Both have modified_files    : {seed_stats['modified_files_both_eval']}")
    print("=" * 78 + "\n")

    conn.close()


if __name__ == "__main__":
    main()
