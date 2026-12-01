import logging
from pathlib import Path
from typing import Any, Generator, List, Optional, Set

import duckdb
import pandas as pd

logger = logging.getLogger(__name__)


def create_duckdb_session(memory_limit: str = "2GB") -> duckdb.DuckDBPyConnection:
    """Initialize an in-memory DuckDB session configured with a strict memory cap."""
    conn = duckdb.connect(database=":memory:")
    conn.execute("PRAGMA threads=4;")
    # memory_limit is validated to avoid unparameterized PRAGMA injection
    safe_limit = str(memory_limit).strip()
    if not safe_limit.replace(".", "").isalnum():
        raise ValueError(f"Invalid memory_limit: {memory_limit}")
    conn.execute(f"SET memory_limit='{safe_limit}';")
    return conn


def _get_parquet_columns(conn: duckdb.DuckDBPyConnection, parquet_path: str | Path) -> Set[str]:
    """Inspect column names of a Parquet file using a parameterized DESCRIBE query."""
    rows = conn.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(parquet_path)]).fetchall()
    return {str(r[0]) for r in rows}


def stream_linked_task_records(
    pr_parquet_path: str | Path,
    issue_parquet_path: str | Path,
    related_issue_parquet_path: str | Path,
    batch_size: int = 1000,
    conn: Optional[duckdb.DuckDBPyConnection] = None,
    pr_commits_parquet_path: Optional[str | Path] = None,
    pr_commit_details_parquet_path: Optional[str | Path] = None,
) -> Generator[pd.DataFrame, None, None]:
    """Stream linked pull request and issue records using parameterized DuckDB queries.

    Enforces `iss.created_at <= pr.created_at` to prevent post-execution leakage.
    Optionally joins `pr_commits` (for head_sha) and `pr_commit_details` (for ground-truth
    Stage 1 / Oracle `modified_files` evaluation ONLY).
    """
    should_close = False
    if conn is None:
        conn = create_duckdb_session()
        should_close = True

    try:
        pr_cols = _get_parquet_columns(conn, pr_parquet_path)
        params: List[Any] = [
            str(pr_parquet_path),
            str(related_issue_parquet_path),
            str(issue_parquet_path),
        ]

        repo_expr = "REGEXP_REPLACE(pr.repo_url, '^https://api\\.github\\.com/repos/', 'https://github.com/')"
        number_expr = "pr.number AS pr_number," if "number" in pr_cols else "NULL::BIGINT AS pr_number,"
        agent_expr = (
            "pr.agent AS agent_id,"
            if "agent" in pr_cols
            else ("pr.agent_id AS agent_id," if "agent_id" in pr_cols else "NULL::VARCHAR AS agent_id,")
        )
        merged_expr = "TRY_CAST(pr.merged_at AS TIMESTAMPTZ) AS merged_at," if "merged_at" in pr_cols else "NULL::TIMESTAMPTZ AS merged_at,"
        closed_raw_expr = "TRY_CAST(pr.closed_at AS TIMESTAMPTZ) AS closed_at," if "closed_at" in pr_cols else "NULL::TIMESTAMPTZ AS closed_at,"
        base_sha_expr = "pr.base_sha AS base_sha," if "base_sha" in pr_cols else "NULL::VARCHAR AS base_sha,"

        extra_ctes: List[str] = []
        extra_joins: List[str] = []

        if "head_sha" in pr_cols:
            head_sha_expr = "pr.head_sha AS head_sha,"
        elif pr_commits_parquet_path is not None:
            head_sha_expr = "pc.head_sha AS head_sha,"
            extra_ctes.append(
                """
                pr_head_shas AS (
                    SELECT pr_id, ANY_VALUE(sha) AS head_sha
                    FROM read_parquet(?)
                    WHERE sha IS NOT NULL
                    GROUP BY pr_id
                )
                """
            )
            params.append(str(pr_commits_parquet_path))
            extra_joins.append("LEFT JOIN pr_head_shas pc ON pr.id = pc.pr_id")
        else:
            head_sha_expr = "NULL::VARCHAR AS head_sha,"

        if pr_commit_details_parquet_path is not None:
            mod_files_expr = "COALESCE(pcd.modified_files, []::VARCHAR[]) AS modified_files,"
            extra_ctes.append(
                """
                pr_mod_files AS (
                    SELECT
                        pr_id,
                        LIST(DISTINCT LTRIM(REPLACE(TRIM(filename), '\\', '/'), '/'))
                            FILTER (WHERE filename IS NOT NULL AND TRIM(filename) <> '') AS modified_files
                    FROM read_parquet(?)
                    GROUP BY pr_id
                )
                """
            )
            params.append(str(pr_commit_details_parquet_path))
            extra_joins.append("LEFT JOIN pr_mod_files pcd ON pr.id = pcd.pr_id")
        elif "modified_files" in pr_cols:
            mod_files_expr = "pr.modified_files AS modified_files,"
        else:
            mod_files_expr = "[]::VARCHAR[] AS modified_files,"

        # Reorder CTE params before FROM/JOIN params since WITH precedes FROM
        with_params: List[Any] = []
        base_params = [
            str(pr_parquet_path),
            str(related_issue_parquet_path),
            str(issue_parquet_path),
        ]
        if pr_commits_parquet_path is not None and "head_sha" not in pr_cols:
            with_params.append(str(pr_commits_parquet_path))
        if pr_commit_details_parquet_path is not None:
            with_params.append(str(pr_commit_details_parquet_path))
        ordered_params = with_params + base_params

        with_clause = f"WITH {', '.join(extra_ctes)}" if extra_ctes else ""
        join_clause = "\n".join(extra_joins)

        query = f"""
        {with_clause}
        SELECT
            pr.id AS pr_id,
            {number_expr}
            {repo_expr} AS repo_url,
            TRY_CAST(pr.created_at AS TIMESTAMPTZ) AS pr_created_at,
            COALESCE(TRY_CAST(pr.closed_at AS TIMESTAMPTZ), TRY_CAST(pr.created_at AS TIMESTAMPTZ)) AS pr_closed_at,
            {merged_expr}
            {closed_raw_expr}
            {agent_expr}
            {base_sha_expr}
            {head_sha_expr}
            {mod_files_expr}
            iss.id AS issue_id,
            iss.title AS issue_title,
            iss.body AS issue_body,
            TRY_CAST(iss.created_at AS TIMESTAMPTZ) AS issue_created_at
        FROM read_parquet(?) pr
        JOIN read_parquet(?) rel ON pr.id = rel.pr_id
        JOIN read_parquet(?) iss ON rel.issue_id = iss.id
        {join_clause}
        WHERE TRY_CAST(iss.created_at AS TIMESTAMPTZ) <= TRY_CAST(pr.created_at AS TIMESTAMPTZ)
        QUALIFY ROW_NUMBER() OVER (PARTITION BY pr.id ORDER BY TRY_CAST(iss.created_at AS TIMESTAMPTZ) ASC, iss.id ASC) = 1
        ORDER BY repo_url, pr_created_at ASC
        """

        cursor = conn.execute(query, ordered_params)
        while True:
            chunk = cursor.fetch_df_chunk(batch_size)
            if chunk.empty:
                break
            logger.info("Yielded task record chunk with %d records", len(chunk))
            yield chunk
    finally:
        if should_close:
            conn.close()


def stream_commit_records(
    commits_parquet_path: str | Path,
    repo_url: Optional[str] = None,
    before_timestamp: Optional[str] = None,
    batch_size: int = 2000,
    conn: Optional[duckdb.DuckDBPyConnection] = None,
) -> Generator[pd.DataFrame, None, None]:
    """Stream historical commit touch records using parameterized column-projected DuckDB queries."""
    should_close = False
    if conn is None:
        conn = create_duckdb_session()
        should_close = True

    filters: List[str] = []
    params: List[Any] = [str(commits_parquet_path)]

    if repo_url:
        filters.append("repo_url = ?")
        params.append(str(repo_url))
    if before_timestamp:
        filters.append("TRY_CAST(committed_at AS TIMESTAMPTZ) < TRY_CAST(? AS TIMESTAMPTZ)")
        params.append(str(before_timestamp))

    where_clause = f"WHERE {' AND '.join(filters)}" if filters else ""

    query = f"""
    SELECT
        repo_url,
        commit_sha,
        file_path,
        committed_at
    FROM read_parquet(?)
    {where_clause}
    ORDER BY committed_at ASC
    """

    try:
        cursor = conn.execute(query, params)
        while True:
            chunk = cursor.fetch_df_chunk(batch_size)
            if chunk.empty:
                break
            if "file_path" in chunk.columns:
                chunk["file_path"] = (
                    chunk["file_path"]
                    .astype(str)
                    .str.replace("\\", "/", regex=False)
                    .str.strip()
                    .str.lstrip("/")
                )
            yield chunk
    finally:
        if should_close:
            conn.close()
