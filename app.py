"""CollisionGuard Offline CSE 572 Demo App (3 Tabs).

Tab 1 ("Live Two-Prompt Sandbox"): runs real exported Stage 1 FootprintRanker
and Stage 2 Monotonic LightGBM + Isotonic Calibration offline on any two custom
issue prompts anchored to an unseen holdout repository snapshot.
Tab 2 ("Verified Holdout Inspector (Unseen Repos)"): inspects 398 locked holdout pairs.
Tab 3 ("SimPy Real-Stream Scheduler (2,035 Tasks)"): explores SimPy queue trade-offs.
"""

from __future__ import annotations

from collections import Counter
import html
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
import streamlit as st

st.set_page_config(page_title="CollisionGuard Demo", layout="wide")

REPO_ROOT = Path(__file__).resolve().parent
EMB_CACHE_DIR = REPO_ROOT / "data/interim/emb_cache"
if EMB_CACHE_DIR.exists():
    os.environ.setdefault("COLLISIONGUARD_EMB_CACHE_DIR", str(EMB_CACHE_DIR))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from collisionguard.conflict.overlap import (  # noqa: E402
    STAGE2_FEATURE_COLUMNS,
    compute_pairwise_overlap_features,
    is_manifest_file,
)
from collisionguard.localization.cochange import CochangePatternMiner  # noqa: E402
from collisionguard.localization.ranker import (  # noqa: E402
    compute_pre_t0_file_history_stats,
    extract_candidate_features,
    parse_utc_epoch,
)
from collisionguard.localization.retrieval import (  # noqa: E402
    HybridRetriever,
    load_sentence_transformer,
    tokenize_path_and_text,
)

DATA_HOLDOUT_PATH = REPO_ROOT / "data/splits/holdout_test.parquet"
SPLIT_MANIFEST_PATH = REPO_ROOT / "data/splits/split_manifest.json"
OOF_PREDICTIONS_PATH = REPO_ROOT / "outputs/oof_predictions.parquet"
PIPELINE_RESULTS_PATH = REPO_ROOT / "outputs/pipeline_results.json"
SIM_SWEEP_PATH = REPO_ROOT / "outputs/sim_sweep.json"
SHAP_TAXONOMY_PATH = REPO_ROOT / "outputs/shap_by_taxonomy.json"
DEMO_BUNDLE_PATH = REPO_ROOT / "data/interim/demo_models/collisionguard_demo_bundle.joblib"

DEFAULT_SANDBOX_REPO = "browser-use/browser-use"
SANDBOX_AGENTS = ["codex", "claude_code", "copilot", "cursor", "devin"]

SANDBOX_PRESETS: Dict[int, Dict[str, Any]] = {
    1: {
        "name": "Preset 1: Overlapping Cross-Agent Tasks (Expect HOLD)",
        "repo": DEFAULT_SANDBOX_REPO,
        "agent_a": "codex",
        "title_a": "Fix max_steps budget in agent/service.py & pyproject.toml",
        "body_a": (
            "Update Agent step loop in browser_use/agent/service.py and browser_use/agent/prompts.py "
            "to clamp max_steps and bump pydantic/openai pins in pyproject.toml."
        ),
        "agent_b": "claude_code",
        "title_b": "Refactor retry backoff in agent/service.py & pyproject.toml",
        "body_b": (
            "Modify browser_use/agent/service.py message retry backoff and update dependency bounds "
            "in pyproject.toml and browser_use/agent/views.py."
        ),
        "overlap_hours": 12.0,
        "tau": 0.15,
    },
    2: {
        "name": "Preset 2: Disjoint Same-Agent Tasks (Expect DISPATCH)",
        "repo": DEFAULT_SANDBOX_REPO,
        "agent_a": "codex",
        "title_a": "Fix typo in docs/customize/browser-settings.mdx",
        "body_a": (
            "Update documentation wording and headless flag example in "
            "docs/customize/browser-settings.mdx."
        ),
        "agent_b": "codex",
        "title_b": "Add cookie test in test_browser_session_cookies.py",
        "body_b": (
            "Verify browser cookie handling inside tests/ci/test_browser_session_cookies.py "
            "and .dockerignore without touching agent core."
        ),
        "overlap_hours": 1.0,
        "tau": 0.15,
    },
}

INJECT_CSS = """
<style>
    .block-container {
        padding-top: 1.0rem;
        padding-bottom: 1.5rem;
        max-width: 1380px;
    }
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] > div,
    [data-testid="stMetricDelta"],
    [data-testid="stMetricDelta"] > div {
        overflow: visible !important;
        text-overflow: clip !important;
        white-space: normal !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.55rem !important;
        line-height: 1.2 !important;
    }
    .kpi-card {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 0.75rem 0.9rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #475569;
        margin-bottom: 0.2rem;
        white-space: normal;
        overflow-wrap: break-word;
        text-overflow: clip;
    }
    .kpi-value {
        font-size: 1.48rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
        margin-bottom: 0.25rem;
        white-space: normal;
        overflow-wrap: break-word;
        text-overflow: clip;
    }
    .kpi-sub {
        font-size: 0.80rem;
        color: #334155;
        line-height: 1.3;
        white-space: normal;
        overflow-wrap: break-word;
        text-overflow: clip;
    }
    .decision-hold {
        background-color: #fdecea;
        border-left: 6px solid #c62828;
        color: #7f1d1d;
        padding: 0.85rem 1.1rem;
        border-radius: 6px;
        font-size: 1.05rem;
        font-weight: 600;
        margin-bottom: 0.75rem;
    }
    .decision-dispatch {
        background-color: #e8f5e9;
        border-left: 6px solid #2e7d32;
        color: #14532d;
        padding: 0.85rem 1.1rem;
        border-radius: 6px;
        font-size: 1.05rem;
        font-weight: 600;
        margin-bottom: 0.75rem;
    }
    .task-card {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.5rem;
    }
    .agent-pill {
        display: inline-block;
        background-color: #e0e7ff;
        color: #1e3a8a;
        border-radius: 999px;
        padding: 0.15rem 0.65rem;
        font-size: 0.85rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }
    .gt-conflict {
        background-color: #fff3e0;
        border: 1px solid #ef6c00;
        border-radius: 8px;
        padding: 0.9rem 1rem;
    }
    .gt-clean {
        background-color: #ecfdf5;
        border: 1px solid #10b981;
        border-radius: 8px;
        padding: 0.9rem 1rem;
    }
    .cg-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.86rem;
        margin-bottom: 0.75rem;
        table-layout: auto;
    }
    .cg-table th {
        text-align: left;
        background-color: #f1f5f9;
        color: #0f172a;
        font-weight: 600;
        padding: 0.45rem 0.55rem;
        border-bottom: 2px solid #cbd5e1;
        white-space: nowrap;
    }
    .cg-table td {
        padding: 0.4rem 0.55rem;
        border-bottom: 1px solid #e2e8f0;
        color: #0f172a;
        vertical-align: top;
        white-space: normal;
        word-break: break-word;
        overflow-wrap: anywhere;
    }
    .badge-overlap {
        display: inline-block;
        background-color: #fef3c7;
        color: #92400e;
        border: 1px solid #f59e0b;
        border-radius: 4px;
        padding: 0.08rem 0.4rem;
        font-size: 0.75rem;
        font-weight: 700;
    }
    .badge-manifest {
        display: inline-block;
        background-color: #e0e7ff;
        color: #1e40af;
        border: 1px solid #93c5fd;
        border-radius: 4px;
        padding: 0.08rem 0.4rem;
        font-size: 0.75rem;
        font-weight: 700;
    }
</style>
"""


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _to_str_list(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, np.ndarray):
        return [str(x) for x in val.tolist() if x is not None]
    if isinstance(val, (list, tuple)):
        return [str(x) for x in val if x is not None]
    return [str(val)] if str(val).strip() else []


def _clean_text(text: Any) -> str:
    if text is None:
        return ""
    s = str(text)
    if s.lower() == "nan":
        return ""
    return re.sub(r"\r\n", "\n", s).strip()


def _truncate_text(text: str, limit: int = 440) -> Tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    cut = text[:limit].rsplit(" ", 1)[0]
    return f"{cut}...", True


def _token_cosine_similarity(text_a: str, text_b: str) -> float:
    toks_a = tokenize_path_and_text(text_a)
    toks_b = tokenize_path_and_text(text_b)
    if not toks_a or not toks_b:
        return 0.0
    ca = Counter(toks_a)
    cb = Counter(toks_b)
    common = set(ca.keys()) & set(cb.keys())
    if not common:
        return 0.0
    dot = sum(ca[t] * cb[t] for t in common)
    norm_a = math.sqrt(sum(v * v for v in ca.values()))
    norm_b = math.sqrt(sum(v * v for v in cb.values()))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def _render_kpi_card(col: Any, label: str, value: str, subtext: str) -> None:
    col.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-sub">{html.escape(subtext)}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def _render_wrapped_table(
    rows: List[Dict[str, Any]],
    columns: List[str],
    badge_cols: Optional[set[str]] = None,
) -> None:
    """Render an HTML table that wraps long paths and values cleanly without '...' truncation."""
    badge_cols = badge_cols or set()
    ths = "".join(f"<th>{html.escape(c)}</th>" for c in columns)
    body_rows: List[str] = []
    for row in rows:
        tds: List[str] = []
        for c in columns:
            raw_val = row.get(c, "")
            s_val = str(raw_val)
            if c in badge_cols and s_val == "YES":
                cell_html = '<span class="badge-overlap">YES</span>'
            elif c in badge_cols and s_val == "Manifest":
                cell_html = '<span class="badge-manifest">Manifest</span>'
            elif c == "File Path":
                cell_html = f"<code>{html.escape(s_val)}</code>"
            else:
                cell_html = html.escape(s_val)
            tds.append(f"<td>{cell_html}</td>")
        body_rows.append(f"<tr>{''.join(tds)}</tr>")

    table_html = (
        f'<table class="cg-table">'
        f"<thead><tr>{ths}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        f"</table>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_cached_encoder() -> Any:
    return load_sentence_transformer("all-MiniLM-L6-v2")


@st.cache_resource(show_spinner=False)
def _load_demo_bundle_cached(bundle_path: str) -> Dict[str, Any]:
    return joblib.load(Path(bundle_path))


def load_demo_bundle(bundle_path: str) -> Optional[Dict[str, Any]]:
    # Check outside the cache so a "not found" result is never cached and a bundle
    # exported while the app is running is picked up on the next rerun.
    if not Path(bundle_path).exists():
        return None
    return _load_demo_bundle_cached(bundle_path)


def _missing_holdout_inputs() -> List[Path]:
    """Locally generated (gitignored) files that Tab 2 needs and a fresh clone lacks."""
    return [p for p in (DATA_HOLDOUT_PATH, OOF_PREDICTIONS_PATH) if not p.exists()]


@st.cache_data(show_spinner=False)
def load_sandbox_repos() -> List[Dict[str, Any]]:
    """List medium-sized unseen holdout repositories (50 to 5,000 pre-t0 files, non-empty commits)."""
    ho = pd.read_parquet(DATA_HOLDOUT_PATH)
    seen: set[str] = set()
    repos: List[Dict[str, Any]] = []
    for _, row in ho.iterrows():
        repo_name = str(row["repo"])
        if repo_name in seen:
            continue
        seen.add(repo_name)
        rel_snap = str(row["snapshot_path"])
        snap_path = REPO_ROOT / rel_snap
        if not snap_path.exists():
            continue
        try:
            snap = _load_json(snap_path)
        except Exception:
            continue
        file_tree = snap.get("file_tree", []) or []
        commits = snap.get("commits", []) or []
        n_files = len(file_tree)
        n_commits = len(commits)
        if 50 <= n_files <= 5000 and n_commits > 0:
            repos.append({
                "repo": repo_name,
                "snapshot_path": rel_snap,
                "n_files": n_files,
                "n_commits": n_commits,
            })

    repos.sort(
        key=lambda r: (
            0 if r["repo"] == DEFAULT_SANDBOX_REPO else 1,
            -r["n_commits"],
            r["n_files"],
        )
    )
    return repos


@st.cache_resource(show_spinner=False)
def build_sandbox_repo_context(repo_name: str, snapshot_rel_path: str) -> Dict[str, Any]:
    """Load pre-t0 repository snapshot, cache HybridRetriever, CochangePatternMiner, and churn stats."""
    snap = _load_json(REPO_ROOT / snapshot_rel_path)
    file_tree: List[str] = snap.get("file_tree", []) or []
    commits: List[Dict[str, Any]] = snap.get("commits", []) or []
    t0 = pd.Timestamp(snap.get("t0_iso"))
    t_ep = parse_utc_epoch(t0)

    if t_ep is not None:
        pre_commits = [
            c for c in commits
            if (parse_utc_epoch(c.get("committed_at")) or 1e18) < t_ep
        ]
    else:
        pre_commits = commits

    history_stats, repo_churn_14d = compute_pre_t0_file_history_stats(pre_commits, t0)
    encoder = load_cached_encoder()
    retriever = HybridRetriever(file_tree, encoder=encoder) if file_tree else None

    cochange_miner = CochangePatternMiner()
    tx_rows = [
        {"commit_sha": c.get("commit_sha", ""), "file_path": fp}
        for c in pre_commits
        for fp in (c.get("files") or [])
    ]
    txs = cochange_miner.build_transactions(tx_rows)
    if txs:
        cochange_miner.fit(txs)

    return {
        "repo": repo_name,
        "snapshot_path": snapshot_rel_path,
        "n_files": len(file_tree),
        "n_commits": len(pre_commits),
        "t0": t0,
        "repo_churn_14d": float(repo_churn_14d),
        "history_stats": history_stats,
        "retriever": retriever,
        "cochange_miner": cochange_miner,
    }


def run_live_sandbox_forecast(
    bundle: Dict[str, Any],
    repo_ctx: Dict[str, Any],
    agent_a: str,
    title_a: str,
    body_a: str,
    agent_b: str,
    title_b: str,
    body_b: str,
    overlap_hours: float,
) -> Dict[str, Any]:
    """Execute full Stage 1 -> Stage 2 -> Isotonic Calibration pipeline on two live prompts."""
    t_start = time.perf_counter()
    encoder = load_cached_encoder()
    retriever: HybridRetriever | None = repo_ctx["retriever"]
    miner: CochangePatternMiner = repo_ctx["cochange_miner"]
    history_stats: Dict[str, Dict[str, Any]] = repo_ctx["history_stats"]
    t0: pd.Timestamp = repo_ctx["t0"]
    repo_churn_14d: float = repo_ctx["repo_churn_14d"]
    stage1_ranker = bundle["stage1_ranker"]
    raw_clf = bundle["stage2_model"]["raw_classifier"]
    calibrator = bundle["stage2_model"]["calibrator"]

    def _localize(title: str, body: str) -> Dict[str, float]:
        if retriever is None or not retriever.file_paths:
            return {}
        res = retriever.retrieve(title, body, retrieval_mode="hybrid")
        if not res.candidate_files:
            return {}
        rows = [
            list(
                extract_candidate_features(
                    candidate_path=fp,
                    issue_title=title,
                    issue_body=body,
                    retrieval_result=res,
                    cochange_miner=miner,
                    file_history_stats=history_stats,
                    task_created_at=t0,
                ).features.values()
            )
            for fp in res.candidate_files
        ]
        probs = stage1_ranker.predict_probabilities(np.asarray(rows, dtype=np.float32))
        return {res.candidate_files[i]: float(probs[i]) for i in range(len(res.candidate_files))}

    fp_a = _localize(title_a, body_a)
    fp_b = _localize(title_b, body_b)

    txt_a = f"{title_a} {body_a}".strip() or "empty issue"
    txt_b = f"{title_b} {body_b}".strip() or "empty issue"
    embs = encoder.encode(
        [txt_a, txt_b],
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    issue_sim = float(np.clip(np.dot(embs[0], embs[1]), -1.0, 1.0))

    pair_feats = compute_pairwise_overlap_features(
        fp_a,
        fp_b,
        issue_text_similarity=issue_sim,
        repo_churn_14d=repo_churn_14d,
        agent_heterogeneity=bool(agent_a != agent_b),
        duration_overlap_hours=float(overlap_hours),
    )

    X_pair = pair_feats.to_array().reshape(1, -1)
    prob_raw = float(raw_clf.predict_proba(X_pair)[0])
    prob_cal = float(calibrator.calibrate([prob_raw])[0])

    cands_a = set(fp_a.keys())
    cands_b = set(fp_b.keys())
    common_cands = cands_a & cands_b

    top_a = sorted(fp_a.items(), key=lambda kv: -kv[1])[:10]
    top_b = sorted(fp_b.items(), key=lambda kv: -kv[1])[:10]

    def _to_table(items: List[Tuple[str, float]], other_cands: set[str]) -> List[Dict[str, Any]]:
        return [
            {
                "File Path": fp,
                "Prob": f"{prob:.4f}",
                "Overlap": "YES" if fp in other_cands else "-",
                "Tag": "Manifest" if is_manifest_file(fp) else "-",
            }
            for fp, prob in items
        ]

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return {
        "prob_cal": prob_cal,
        "prob_raw": prob_raw,
        "features": pair_feats.features,
        "top_a_rows": _to_table(top_a, cands_b),
        "top_b_rows": _to_table(top_b, cands_a),
        "n_common_cands": len(common_cands),
        "elapsed_ms": elapsed_ms,
        "repo": repo_ctx["repo"],
    }


@st.cache_data(show_spinner=False)
def load_summary_artifacts() -> Dict[str, Any]:
    """Load real benchmark, split, SHAP, and SimPy sweep JSON files."""
    return {
        "pipeline_results": _load_json(PIPELINE_RESULTS_PATH),
        "split_manifest": _load_json(SPLIT_MANIFEST_PATH),
        "sim_sweep": _load_json(SIM_SWEEP_PATH),
        "shap_by_taxonomy": _load_json(SHAP_TAXONOMY_PATH),
    }


@st.cache_data(show_spinner=False)
def load_holdout_pairs() -> Tuple[pd.DataFrame, Dict[str, str], List[str]]:
    """Join locked unseen-repo holdout pairs with calibrated Stage 2 predictions and pin 3 curated cases."""
    holdout_df = pd.read_parquet(DATA_HOLDOUT_PATH)
    oof_df = pd.read_parquet(OOF_PREDICTIONS_PATH)
    oof_holdout = oof_df[oof_df["split"] == "holdout_test"].copy()

    pred_cols = [
        "pair_id",
        "primary_taxonomy",
        "prob_raw",
        "prob_cal",
        "prob_bm25",
        "prob_logreg",
        "prob_single_stage",
        "prob_oracle",
        "prob_owhadi",
    ]
    merged = holdout_df.merge(oof_holdout[pred_cols], on="pair_id", how="inner")
    merged = merged.reset_index(drop=True)

    readable = (
        merged["issue_title_a"].fillna("").astype(str).str.len().ge(10)
        & merged["issue_title_b"].fillna("").astype(str).str.len().ge(10)
        & merged["issue_body_a"].fillna("").astype(str).str.len().ge(40)
        & merged["issue_body_b"].fillna("").astype(str).str.len().ge(40)
    )

    curated_ids: Dict[str, str] = {}
    used_ids: set[str] = set()

    def _pin(pool: pd.DataFrame, label: str) -> None:
        # Skip a curated slot instead of raising IndexError when no pair qualifies.
        if pool.empty:
            return
        pid = str(pool.iloc[0]["pair_id"])
        curated_ids[pid] = label
        used_ids.add(pid)

    # Curated 1: Cross-Agent Conflict Caught
    c1_pool = merged[
        (merged["label"] == 1)
        & (merged["agent_a"] != merged["agent_b"])
        & (merged["prob_cal"] >= 0.15)
        & (~merged["has_manifest_conflict"].fillna(False))
        & readable
    ].sort_values(["prob_cal", "prob_raw"], ascending=[False, False])
    if c1_pool.empty:
        c1_pool = merged[
            (merged["label"] == 1)
            & (merged["agent_a"] != merged["agent_b"])
            & (merged["prob_cal"] >= 0.15)
        ].sort_values(["prob_cal", "prob_raw"], ascending=[False, False])
    _pin(c1_pool, "Curated 1: Cross-Agent Conflict Caught")

    # Curated 2: Manifest Collision Caught
    manifest_flag = merged["has_manifest_conflict"].fillna(False) | (
        merged["primary_taxonomy"].fillna("") == "manifest"
    )
    c2_pool = merged[
        (merged["label"] == 1) & manifest_flag & (~merged["pair_id"].isin(used_ids))
    ].copy()
    c2_pool["caught_15"] = c2_pool["prob_cal"] >= 0.15
    c2_pool["readable_ok"] = readable.loc[c2_pool.index]
    c2_pool = c2_pool.sort_values(
        ["caught_15", "readable_ok", "prob_cal", "prob_raw"],
        ascending=[False, False, False, False],
    )
    _pin(c2_pool, "Curated 2: Manifest Collision Caught")

    # Curated 3: Clean Pair Dispatched
    c3_pool = merged[
        (merged["label"] == 0)
        & (merged["prob_cal"] < 0.15)
        & (~merged["pair_id"].isin(used_ids))
        & readable
    ].sort_values(["prob_cal", "prob_raw"], ascending=[True, True])
    if c3_pool.empty:
        c3_pool = merged[
            (merged["label"] == 0)
            & (merged["prob_cal"] < 0.15)
            & (~merged["pair_id"].isin(used_ids))
        ].sort_values(["prob_cal", "prob_raw"], ascending=[True, True])
    _pin(c3_pool, "Curated 3: Clean Pair Dispatched")

    rest_ids = (
        merged[~merged["pair_id"].isin(used_ids)]
        .sort_values(["prob_cal", "prob_raw"], ascending=[False, False])["pair_id"]
        .astype(str)
        .tolist()
    )
    ordered_pair_ids = list(curated_ids) + rest_ids
    return merged, curated_ids, ordered_pair_ids


@st.cache_data(show_spinner=False)
def compute_live_pre_t0_signals(
    pair_id: str,
    snapshot_rel_path: str,
    title_a: str,
    body_a: str,
    title_b: str,
    body_b: str,
    issue_created_a_iso: str,
    issue_created_b_iso: str,
    agent_a: str,
    agent_b: str,
    overlap_duration_hours: float,
) -> Dict[str, Any]:
    """Compute real pre-t0 lexical Stage 1 + repository churn signals from cached snapshot JSON."""
    snap_path = REPO_ROOT / snapshot_rel_path
    repo_churn_14d = 0.0
    n_tree_files = 0
    n_pre_commits = 0
    overlap_feats: Dict[str, float] = {}
    common_bm25_top50: List[str] = []

    text_a = f"{title_a} {body_a}".strip()
    text_b = f"{title_b} {body_b}".strip()
    token_cos = _token_cosine_similarity(text_a, text_b)
    agent_hetero = 1.0 if agent_a != agent_b else 0.0

    if snap_path.exists():
        snap = _load_json(snap_path)
        file_tree: List[str] = snap.get("file_tree", []) or []
        commits: List[Dict[str, Any]] = snap.get("commits", []) or []
        n_tree_files = len(file_tree)
        n_pre_commits = len(commits)

        t_ref = max(pd.Timestamp(issue_created_a_iso), pd.Timestamp(issue_created_b_iso))
        _, repo_churn_14d = compute_pre_t0_file_history_stats(commits, t_ref)

        probs_a: Dict[str, float] = {}
        probs_b: Dict[str, float] = {}
        if file_tree:
            corpus = [tokenize_path_and_text(p) for p in file_tree]
            if any(len(toks) > 0 for toks in corpus):
                bm25 = BM25Okapi(corpus)
                scores_a = bm25.get_scores(tokenize_path_and_text(text_a))
                scores_b = bm25.get_scores(tokenize_path_and_text(text_b))

                def _top_probs(scores: np.ndarray, k: int = 50) -> Dict[str, float]:
                    top_idx = np.argsort(scores)[::-1][:k]
                    pos_pairs = [(file_tree[i], float(scores[i])) for i in top_idx if scores[i] > 0]
                    if not pos_pairs:
                        return {}
                    max_s = pos_pairs[0][1]
                    return {fp: min(0.85, 0.05 + 0.55 * (sc / max_s)) for fp, sc in pos_pairs}

                probs_a = _top_probs(scores_a)
                probs_b = _top_probs(scores_b)
                common_bm25_top50 = sorted(set(probs_a.keys()) & set(probs_b.keys()))

        overlap_feats = compute_pairwise_overlap_features(
            probs_a,
            probs_b,
            issue_text_similarity=token_cos,
            repo_churn_14d=repo_churn_14d,
            agent_heterogeneity=agent_hetero,
            duration_overlap_hours=overlap_duration_hours,
        ).features
    else:
        overlap_feats = compute_pairwise_overlap_features(
            {},
            {},
            issue_text_similarity=token_cos,
            repo_churn_14d=0.0,
            agent_heterogeneity=agent_hetero,
            duration_overlap_hours=overlap_duration_hours,
        ).features

    return {
        "pair_id": pair_id,
        "snapshot_files": n_tree_files,
        "pre_t0_commits": n_pre_commits,
        "common_bm25_top50": common_bm25_top50,
        "features": overlap_feats,
    }


def _render_header_strip(artifacts: Dict[str, Any]) -> None:
    st.title("CollisionGuard: Pre-Execution Merge Conflict Forecaster")
    pr = artifacts["pipeline_results"]
    sm = artifacts["split_manifest"]
    sim = artifacts["sim_sweep"]

    total_pairs = int(sm["train_dev"]["n_pairs"] + sm["holdout_test"]["n_pairs"])
    total_repos = int(sm["train_dev"]["n_repos"] + sm["holdout_test"]["n_repos"])
    total_conflicts = int(sm["train_dev"]["n_conflicts"] + sm["holdout_test"]["n_conflicts"])
    conflict_rate = total_conflicts / total_pairs if total_pairs else 0.0

    s1_ho = pr["holdout_test"]["stage1"]
    s2_cg = pr["holdout_test"]["stage2"]["CollisionGuard (Cal.)"]

    cg_15 = next(r for r in sim["sweep"] if abs(float(r["tau"]) - 0.15) < 1e-9)
    rnd_15 = next(r for r in sim["random_baseline_sweep"] if abs(float(r["tau"]) - 0.15) < 1e-9)

    c1, c2, c3, c4 = st.columns(4)
    _render_kpi_card(
        c1,
        label="Replayed AIDev v5 Cohort",
        value=f"{total_pairs:,} pairs",
        subtext=f"{total_repos:,} repos | {conflict_rate:.2%} conflict rate ({total_conflicts} conflicts)",
    )
    _render_kpi_card(
        c2,
        label="Stage 1 Holdout",
        value=f"{s1_ho['hit_at_50']:.4f} Hit@50",
        subtext=f"{s1_ho['hit_at_10']:.4f} Hit@10 | {int(s1_ho['n_eval_tasks'])} tasks, {sm['holdout_test']['n_repos']} unseen repos",
    )
    _render_kpi_card(
        c3,
        label="Stage 2 Holdout (Cal.)",
        value=f"{s2_cg['roc_auc']['point']:.4f} ROC-AUC",
        subtext=f"{s2_cg['pr_auc']['point']:.4f} PR-AUC | {s2_cg['ece']['point']:.4f} ECE",
    )
    _render_kpi_card(
        c4,
        label="SimPy Gating (tau = 0.15)",
        value=f"{cg_15['conflicts_avoided_pct']:.1f}% avoided",
        subtext=f"{cg_15['mean_delay_hours']:.2f}h delay vs. {rnd_15['conflicts_avoided_pct']:.1f}% Random ({rnd_15['mean_delay_hours']:.2f}h)",
    )
    st.divider()


def _init_sandbox_state(default_repo: str) -> None:
    p1 = SANDBOX_PRESETS[1]
    defaults = {
        "active_preset": "preset_1",
        "sb_repo": default_repo,
        "sb_agent_a": p1["agent_a"],
        "sb_title_a": p1["title_a"],
        "sb_body_a": p1["body_a"],
        "sb_agent_b": p1["agent_b"],
        "sb_title_b": p1["title_b"],
        "sb_body_b": p1["body_b"],
        "sb_overlap": p1["overlap_hours"],
        "sb_tau": p1["tau"],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _apply_sandbox_preset(preset_id: int, target_repo: str) -> None:
    preset = SANDBOX_PRESETS[preset_id]
    st.session_state["active_preset"] = f"preset_{preset_id}"
    st.session_state["sb_repo"] = target_repo
    st.session_state["sb_agent_a"] = preset["agent_a"]
    st.session_state["sb_title_a"] = preset["title_a"]
    st.session_state["sb_body_a"] = preset["body_a"]
    st.session_state["sb_agent_b"] = preset["agent_b"]
    st.session_state["sb_title_b"] = preset["title_b"]
    st.session_state["sb_body_b"] = preset["body_b"]
    st.session_state["sb_overlap"] = preset["overlap_hours"]
    st.session_state["sb_tau"] = preset["tau"]
    st.session_state["sb_trigger_run"] = True


def _clear_active_preset() -> None:
    st.session_state["active_preset"] = None


def _on_sandbox_repo_change() -> None:
    st.session_state["active_preset"] = None
    st.session_state["sb_trigger_run"] = True


def _trigger_sandbox_run() -> None:
    st.session_state["sb_trigger_run"] = True


def _render_sandbox_tab() -> None:
    bundle = load_demo_bundle(str(DEMO_BUNDLE_PATH))
    if bundle is None:
        st.warning("Exported Stage 1 + Stage 2 demo model bundle not found.")
        st.code(
            "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
            "COLLISIONGUARD_EMB_CACHE_DIR=data/interim/emb_cache "
            ".venv/bin/python scripts/export_demo_models.py",
            language="bash",
        )
        return

    repos = load_sandbox_repos() if DATA_HOLDOUT_PATH.exists() else []
    if not repos:
        st.error("No valid medium-sized unseen holdout repository snapshots found under data/interim/repo_snapshots/.")
        return

    repo_map = {r["repo"]: r for r in repos}
    repo_names = [r["repo"] for r in repos]
    default_repo = DEFAULT_SANDBOX_REPO if DEFAULT_SANDBOX_REPO in repo_map else repo_names[0]
    _init_sandbox_state(default_repo)
    if st.session_state["sb_repo"] not in repo_map:
        st.session_state["sb_repo"] = default_repo

    active_preset = st.session_state.get("active_preset")
    b1, b2 = st.columns(2)
    b1.button(
        SANDBOX_PRESETS[1]["name"],
        on_click=_apply_sandbox_preset,
        args=(1, default_repo),
        key="sb_preset1_btn",
        width="stretch",
        type="primary" if active_preset == "preset_1" else "secondary",
    )
    b2.button(
        SANDBOX_PRESETS[2]["name"],
        on_click=_apply_sandbox_preset,
        args=(2, default_repo),
        key="sb_preset2_btn",
        width="stretch",
        type="primary" if active_preset == "preset_2" else "secondary",
    )

    selected_repo = st.selectbox(
        "Unseen Holdout Repository Snapshot (50 to 5,000 pre-t0 files)",
        options=repo_names,
        key="sb_repo",
        on_change=_on_sandbox_repo_change,
        format_func=lambda rn: f"{rn} ({repo_map[rn]['n_files']} files, {repo_map[rn]['n_commits']} commits)",
    )
    repo_meta = repo_map[selected_repo]
    repo_ctx = build_sandbox_repo_context(selected_repo, repo_meta["snapshot_path"])
    st.caption(
        f"Snapshot anchored pre-t0 on unseen holdout repo `{selected_repo}`: "
        f"`{repo_ctx['n_files']:,}` tracked files | `{repo_ctx['n_commits']}` prior commits | "
        f"`repo_churn_14d = {repo_ctx['repo_churn_14d']:.0f}` commits."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Task A (Active Concurrent Task)")
        st.selectbox("Coding Agent (Task A)", options=SANDBOX_AGENTS, key="sb_agent_a", on_change=_clear_active_preset)
        st.text_area("Issue Title (Task A)", height=68, key="sb_title_a", on_change=_clear_active_preset)
        st.text_area("Issue Description (Task A)", height=105, key="sb_body_a", on_change=_clear_active_preset)
    with col_b:
        st.subheader("Task B (Incoming Task at Dispatch Gate)")
        st.selectbox("Coding Agent (Task B)", options=SANDBOX_AGENTS, key="sb_agent_b", on_change=_clear_active_preset)
        st.text_area("Issue Title (Task B)", height=68, key="sb_title_b", on_change=_clear_active_preset)
        st.text_area("Issue Description (Task B)", height=105, key="sb_body_b", on_change=_clear_active_preset)

    s1, s2, s3 = st.columns([1.2, 1.2, 1.0])
    with s1:
        overlap_hours = st.slider(
            "Estimated Concurrent Overlap (hours)",
            min_value=0.5,
            max_value=48.0,
            step=0.5,
            format="%.1f",
            key="sb_overlap",
            on_change=_clear_active_preset,
        )
    with s2:
        tau = st.slider(
            "Dispatch Threshold (tau)",
            min_value=0.05,
            max_value=0.50,
            step=0.05,
            format="%.2f",
            key="sb_tau",
            on_change=_clear_active_preset,
        )
    with s3:
        st.write("")
        st.write("")
        st.button(
            "Run Live Pre-Execution Forecast",
            on_click=_trigger_sandbox_run,
            key="sb_run_btn",
            type="primary",
            width="stretch",
        )

    last_res = st.session_state.get("sb_last_result")
    repo_changed = last_res is None or last_res.get("repo") != selected_repo
    should_run = st.session_state.pop("sb_trigger_run", False) or repo_changed
    if should_run:
        st.session_state["sb_last_result"] = run_live_sandbox_forecast(
            bundle=bundle,
            repo_ctx=repo_ctx,
            agent_a=st.session_state["sb_agent_a"],
            title_a=st.session_state["sb_title_a"],
            body_a=st.session_state["sb_body_a"],
            agent_b=st.session_state["sb_agent_b"],
            title_b=st.session_state["sb_title_b"],
            body_b=st.session_state["sb_body_b"],
            overlap_hours=float(overlap_hours),
        )

    result = st.session_state["sb_last_result"]
    prob_cal = float(result["prob_cal"])
    prob_raw = float(result["prob_raw"])
    is_hold = prob_cal >= float(tau)
    pair_type = "Cross-Agent" if st.session_state["sb_agent_a"] != st.session_state["sb_agent_b"] else "Same-Agent"

    if is_hold:
        st.markdown(
            f'<div class="decision-hold">HOLD TASK B (Serialize) &mdash; Calibrated risk '
            f'P<sub>cal</sub> = {prob_cal:.4f} &ge; active threshold &tau; = {tau:.2f}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="decision-dispatch">DISPATCH IN PARALLEL &mdash; Calibrated risk '
            f'P<sub>cal</sub> = {prob_cal:.4f} &lt; active threshold &tau; = {tau:.2f}</div>',
            unsafe_allow_html=True,
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Calibrated Risk Score (P_cal)", f"{prob_cal:.4f}")
    m1.caption("Out-of-fold isotonic calibrated")
    m2.metric("Raw Model Score", f"{prob_raw:.4f}")
    m2.caption("Stage 2 monotonic LightGBM")
    m3.metric(
        "Active Threshold (tau)",
        f"{tau:.2f}",
        delta=f"Margin: {prob_cal - tau:+.4f}",
        delta_color="inverse" if is_hold else "normal",
    )
    m4.metric("Agent Pair Type", pair_type)
    m4.caption(f"{st.session_state['sb_agent_a']} vs {st.session_state['sb_agent_b']}")

    st.caption(
        f"Live Stage 1 + Stage 2 inference completed on `{result['repo']}` in "
        f"`{result['elapsed_ms']:.1f} ms` ({result['n_common_cands']} overlapping files across Top-80 candidate pools)."
    )

    fp_a_col, fp_b_col = st.columns(2)
    with fp_a_col:
        st.subheader("Stage 1 Top-10 Footprint: Task A")
        _render_wrapped_table(
            result["top_a_rows"],
            columns=["File Path", "Prob", "Overlap", "Tag"],
            badge_cols={"Overlap", "Tag"},
        )
    with fp_b_col:
        st.subheader("Stage 1 Top-10 Footprint: Task B")
        _render_wrapped_table(
            result["top_b_rows"],
            columns=["File Path", "Prob", "Overlap", "Tag"],
            badge_cols={"Overlap", "Tag"},
        )

    st.subheader("Stage 2 Computed Pre-Execution Feature Vector")
    feats = result["features"]
    feat_rows = [
        {"Feature": col, "Value": f"{float(feats[col]):.4f}"}
        for col in STAGE2_FEATURE_COLUMNS
    ]
    _render_wrapped_table(feat_rows, columns=["Feature", "Value"])


def _plot_shap_taxonomy(shap_data: Dict[str, Any], tax_key: str) -> plt.Figure:
    entry = shap_data.get(tax_key) or shap_data["content"]
    mean_abs = entry["mean_abs_shap"]
    sorted_items = sorted(mean_abs.items(), key=lambda kv: kv[1])
    names = [k for k, _ in sorted_items]
    vals = [float(v) for _, v in sorted_items]

    fig, ax = plt.subplots(figsize=(5.8, 3.6), dpi=160)
    colors = ["#1f4e79" if v >= 0.35 else "#5b8ab8" for v in vals]
    bars = ax.barh(names, vals, color=colors, edgecolor="#0f2942", linewidth=0.5)
    for bar, v in zip(bars, vals):
        ax.text(
            v + 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.3f}",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlim(0, max(vals) * 1.22 if vals else 1.0)
    ax.set_xlabel("Mean |TreeSHAP value| (train_dev OOF)", fontsize=9.5)
    ax.set_title(f"Top Drivers: {tax_key} (n={entry['count']})", fontsize=10.5, fontweight="bold")
    ax.tick_params(axis="both", labelsize=8.5)
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    fig.tight_layout()
    return fig


def _render_pair_inspector_tab(
    merged_df: pd.DataFrame,
    curated_ids: Dict[str, str],
    ordered_pair_ids: List[str],
    artifacts: Dict[str, Any],
) -> None:
    by_id = merged_df.set_index("pair_id", drop=False)

    def _format_pair(pid: str) -> str:
        row = by_id.loc[pid]
        prefix = f"[{curated_ids[pid]}]" if pid in curated_ids else "[Holdout]"
        return (
            f"{prefix} {row['repo']} | {row['agent_a']} vs {row['agent_b']} | "
            f"P_cal={row['prob_cal']:.4f} ({pid})"
        )

    ctrl1, ctrl2 = st.columns([2.4, 1.0])
    with ctrl1:
        selected_pid = st.selectbox(
            "Select Unseen-Repository Holdout Pair (398 total pairs across 74 held-out repos)",
            options=ordered_pair_ids,
            index=0,
            format_func=_format_pair,
            key="inspector_pair_id",
        )
    with ctrl2:
        tau = st.slider(
            "Dispatch Threshold (tau)",
            min_value=0.05,
            max_value=0.50,
            value=0.15,
            step=0.05,
            format="%.2f",
            key="inspector_tau",
        )

    row = by_id.loc[selected_pid]
    prob_cal = float(row["prob_cal"])
    prob_raw = float(row["prob_raw"])
    is_hold = prob_cal >= tau
    agent_a = str(row["agent_a"])
    agent_b = str(row["agent_b"])
    pair_type = "Cross-Agent" if agent_a != agent_b else "Same-Agent"

    if is_hold:
        st.markdown(
            f'<div class="decision-hold">HOLD TASK B (Serialize) &mdash; Calibrated risk '
            f'P<sub>cal</sub> = {prob_cal:.4f} &ge; active threshold &tau; = {tau:.2f}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="decision-dispatch">DISPATCH IN PARALLEL &mdash; Calibrated risk '
            f'P<sub>cal</sub> = {prob_cal:.4f} &lt; active threshold &tau; = {tau:.2f}</div>',
            unsafe_allow_html=True,
        )

    m1, m2, m3 = st.columns(3)
    m1.metric("Calibrated Risk Score (P_cal)", f"{prob_cal:.4f}")
    m1.caption(f"Raw Stage 2 score: {prob_raw:.4f}")
    m2.metric(
        "Active Threshold (tau)",
        f"{tau:.2f}",
        delta=f"Margin: {prob_cal - tau:+.4f}",
        delta_color="inverse" if is_hold else "normal",
    )
    m3.metric("Agent Pair Type", pair_type)
    m3.caption(f"{agent_a} vs {agent_b}")

    col_a, col_b = st.columns(2)
    for col, suffix, label in [
        (col_a, "a", "Task A (Concurrent Active / Base Task)"),
        (col_b, "b", "Task B (Incoming Task at Dispatch Gate)"),
    ]:
        with col:
            title = _clean_text(row[f"issue_title_{suffix}"]) or "(No title)"
            body = _clean_text(row[f"issue_body_{suffix}"]) or "(No issue body recorded)"
            short_body, truncated = _truncate_text(body, limit=420)
            pr_num = int(row[f"pr_number_{suffix}"])
            ag = str(row[f"agent_{suffix}"])
            iss_ts = pd.Timestamp(row[f"issue_created_at_{suffix}"]).strftime("%Y-%m-%d %H:%M UTC")
            pr_ts = pd.Timestamp(row[f"pr_created_at_{suffix}"]).strftime("%Y-%m-%d %H:%M UTC")

            st.markdown(
                f"""<div class="task-card">
                <div style="font-size:0.85rem;color:#475569;margin-bottom:0.25rem;">
                    <b>{label}</b> &bull; <code>{html.escape(str(row['repo']))}</code> (PR #{pr_num})
                </div>
                <div style="margin-bottom:0.4rem;">
                    <span class="agent-pill">{html.escape(ag)}</span>
                    <span style="font-size:0.82rem;color:#475569;">Issue t<sub>0</sub>: {iss_ts} | PR opened: {pr_ts}</span>
                </div>
                <div style="font-size:1.0rem;font-weight:600;color:#0f172a;margin-bottom:0.35rem;">{html.escape(title)}</div>
                </div>""",
                unsafe_allow_html=True,
            )
            st.caption("Pre-t0 Issue Description")
            st.write(short_body)
            if truncated:
                with st.expander(f"Expand full Task {suffix.upper()} body ({len(body):,} chars)"):
                    st.text(body)

    signals = compute_live_pre_t0_signals(
        pair_id=str(row["pair_id"]),
        snapshot_rel_path=str(row["snapshot_path"]),
        title_a=_clean_text(row["issue_title_a"]),
        body_a=_clean_text(row["issue_body_a"]),
        title_b=_clean_text(row["issue_title_b"]),
        body_b=_clean_text(row["issue_body_b"]),
        issue_created_a_iso=str(row["issue_created_at_a"]),
        issue_created_b_iso=str(row["issue_created_at_b"]),
        agent_a=agent_a,
        agent_b=agent_b,
        overlap_duration_hours=float(row["overlap_duration_hours"]),
    )
    feats = signals["features"]

    sig_col, shap_col = st.columns([1.15, 1.0])
    with sig_col:
        st.subheader("Pre-Execution Signal Summary")
        st.caption(
            f"Computed strictly from pre-t0 snapshot (`{signals['snapshot_files']:,}` tracked files, "
            f"`{signals['pre_t0_commits']}` prior commits) + Stage 2 saved holdout scores."
        )
        sig_rows = [
            {"Pre-Execution Signal": "agent_heterogeneity (cross-agent)", "Value": f"{feats['agent_heterogeneity']:.0f} ({pair_type})"},
            {"Pre-Execution Signal": "duration_overlap_hours", "Value": f"{feats['duration_overlap_hours']:.2f} h"},
            {"Pre-Execution Signal": "repo_churn_14d (pre-t0 commits)", "Value": f"{feats['repo_churn_14d']:.0f}"},
            {"Pre-Execution Signal": "issue_token_cosine (A vs B text)", "Value": f"{feats['issue_text_similarity']:.4f}"},
            {"Pre-Execution Signal": "jaccard_candidate_overlap (BM25@50)", "Value": f"{feats['jaccard_candidate_overlap']:.4f}"},
            {"Pre-Execution Signal": "expected_overlap (BM25@50)", "Value": f"{feats['expected_overlap']:.4f}"},
            {"Pre-Execution Signal": "p_any_overlap (BM25@50)", "Value": f"{feats['p_any_overlap']:.4f}"},
            {"Pre-Execution Signal": "manifest_overlap (BM25@50)", "Value": f"{feats['manifest_overlap']:.4f}"},
            {"Pre-Execution Signal": "Stage 2 Baselines (LogReg / Single-Stage / BM25)", "Value": f"{row['prob_logreg']:.4f} / {row['prob_single_stage']:.4f} / {row['prob_bm25']:.4f}"},
        ]
        _render_wrapped_table(sig_rows, columns=["Pre-Execution Signal", "Value"])

    with shap_col:
        st.subheader("Global Stage 2 TreeSHAP Drivers")
        shap_data = artifacts["shap_by_taxonomy"]
        tax_choices = list(shap_data.keys())
        default_tax = "content" if "content" in tax_choices else tax_choices[0]
        selected_tax = st.selectbox(
            "Conflict Taxonomy Cohort (from outputs/shap_by_taxonomy.json)",
            options=tax_choices,
            index=tax_choices.index(default_tax),
            key="shap_tax_select",
        )
        fig = _plot_shap_taxonomy(shap_data, selected_tax)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    st.divider()
    reveal = st.toggle("Reveal Actual git merge-tree Ground Truth", value=False, key="gt_reveal_toggle")
    if reveal:
        actual_conflict = int(row["label"]) == 1
        outcome_str = "CONFLICT" if actual_conflict else "CLEAN"
        primary_tax = str(row["primary_taxonomy"])
        has_manifest = bool(row["has_manifest_conflict"])
        conflict_files = _to_str_list(row["conflict_files"])
        conflict_types = _to_str_list(row["conflict_types"])

        if actual_conflict and is_hold:
            verdict = "True Positive — Conflict Caught Pre-Execution"
        elif actual_conflict and not is_hold:
            verdict = "False Negative — Conflict Missed at Current Tau"
        elif not actual_conflict and not is_hold:
            verdict = "True Negative — Clean Pair Dispatched Without Delay"
        else:
            verdict = "False Positive — Held Clean Pair at Current Tau"

        box_cls = "gt-conflict" if actual_conflict else "gt-clean"
        st.markdown(
            f'<div class="{box_cls}"><b>Actual git merge-tree Outcome: {outcome_str}</b> '
            f'&nbsp;|&nbsp; <span>{verdict}</span></div>',
            unsafe_allow_html=True,
        )

        g1, g2, g3 = st.columns(3)
        g1.metric("Primary Taxonomy", primary_tax)
        g2.metric("Manifest Collision Flag", "Yes" if has_manifest else "No")
        g3.metric("Conflicted Files Count", str(len(conflict_files)))

        if conflict_types:
            st.write("**Git merge-tree conflict markers:**", ", ".join(sorted(set(conflict_types))))
        if conflict_files:
            manifest_hits = [f for f in conflict_files if is_manifest_file(f)]
            if manifest_hits:
                st.write("**Manifest / Build Files in Conflict:**", ", ".join(f"`{f}`" for f in manifest_hits[:12]))
            preview_files = conflict_files[:20]
            more = f" (+{len(conflict_files) - 20} more)" if len(conflict_files) > 20 else ""
            st.write(f"**Conflicted Files{more}:**")
            cfile_rows = [
                {"File Path": fp, "Tag": "Manifest" if is_manifest_file(fp) else "-"}
                for fp in preview_files
            ]
            _render_wrapped_table(cfile_rows, columns=["File Path", "Tag"], badge_cols={"Tag"})


def _plot_pareto_interactive(
    sweep: List[Dict[str, Any]],
    pareto: List[Dict[str, Any]],
    random_sweep: List[Dict[str, Any]],
    selected_tau: float,
) -> plt.Figure:
    cg_sorted = sorted(sweep, key=lambda r: float(r["tau"]))
    rnd_sorted = sorted(random_sweep, key=lambda r: float(r["tau"]))
    pareto_sorted = sorted(pareto, key=lambda r: float(r["mean_delay_hours"]))

    cg_delays = [float(r["mean_delay_hours"]) for r in cg_sorted]
    cg_avoid = [float(r["conflicts_avoided_pct"]) for r in cg_sorted]

    rnd_delays = [float(r["mean_delay_hours"]) for r in rnd_sorted]
    rnd_avoid = [float(r["conflicts_avoided_pct"]) for r in rnd_sorted]

    par_delays = [float(r["mean_delay_hours"]) for r in pareto_sorted]
    par_avoid = [float(r["conflicts_avoided_pct"]) for r in pareto_sorted]

    sel_cg = min(cg_sorted, key=lambda r: abs(float(r["tau"]) - selected_tau))
    sel_rnd = min(rnd_sorted, key=lambda r: abs(float(r["tau"]) - selected_tau))

    fig, ax = plt.subplots(figsize=(8.6, 4.9), dpi=160)
    ax.plot(
        cg_delays,
        cg_avoid,
        color="#6a95c4",
        linestyle="-",
        marker="o",
        markersize=4.5,
        linewidth=1.5,
        alpha=0.85,
        label="CollisionGuard Sweep (tau 0.00-1.00)",
    )
    if par_delays:
        ax.plot(
            par_delays,
            par_avoid,
            color="#0b2e59",
            linestyle="-",
            marker="D",
            markersize=6.0,
            linewidth=2.3,
            label="Pareto-Optimal Frontier",
        )
    ax.plot(
        rnd_delays,
        rnd_avoid,
        color="#64748b",
        linestyle="--",
        marker="s",
        markersize=4.5,
        linewidth=1.8,
        alpha=0.9,
        label="Matched Random Holding (5-seed avg)",
    )

    sx, sy = float(sel_cg["mean_delay_hours"]), float(sel_cg["conflicts_avoided_pct"])
    rx, ry = float(sel_rnd["mean_delay_hours"]), float(sel_rnd["conflicts_avoided_pct"])

    ax.scatter([sx], [sy], color="#d62728", s=220, marker="*", zorder=6, label=f"CollisionGuard @ tau={selected_tau:.2f}")
    ax.scatter([rx], [ry], color="#ff7f0e", s=110, marker="s", edgecolor="#1e293b", linewidth=1.2, zorder=6, label=f"Random @ tau={selected_tau:.2f}")
    ax.plot([sx, rx], [sy, ry], color="#94a3b8", linestyle=":", linewidth=1.3, zorder=4)

    offset_x = 16 if sx < 20.0 else -110
    offset_y = -18 if sy > 88.0 else 14
    ax.annotate(
        f"tau={selected_tau:.2f}\nCG: {sy:.1f}% ({sx:.2f}h)\nRnd: {ry:.1f}% ({rx:.2f}h)",
        xy=(sx, sy),
        xytext=(offset_x, offset_y),
        textcoords="offset points",
        ha="left",
        fontsize=9.2,
        fontweight="bold",
        color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fff7ed", ec="#d62728", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.3),
        zorder=7,
    )

    ax.set_xlabel("Mean Queueing Delay per Task (hours)", fontsize=11)
    ax.set_ylabel("Conflicts Avoided (%)", fontsize=11)
    ax.set_title("Real-Stream SimPy Scheduling Trade-off (2,035 Tasks / 370 Isolated Repos)", fontsize=12, fontweight="bold")
    ax.set_ylim(-5, 106)
    ax.set_xlim(-1.0, max(cg_delays + [10.0]) + 1.5)
    ax.tick_params(axis="both", labelsize=10)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.8, framealpha=0.94)
    fig.tight_layout()
    return fig


def _render_simpy_scheduler_tab(artifacts: Dict[str, Any]) -> None:
    sim = artifacts["sim_sweep"]
    sweep = sim["sweep"]
    rnd_sweep = sim["random_baseline_sweep"]
    pareto = sim.get("pareto_frontier", [])
    meta = sim["metadata"]

    tau_options = sorted({round(float(r["tau"]), 2) for r in sweep})
    if "sim_tau" not in st.session_state:
        st.session_state["sim_tau"] = 0.15 if 0.15 in tau_options else tau_options[0]

    def _set_tau(val: float) -> None:
        st.session_state["sim_tau"] = round(float(val), 2)

    st.caption(
        f"Replay stream: {int(meta['n_tasks']):,} tasks across {int(meta['n_repos'])} repo-isolated FIFOs "
        f"({int(meta['n_conflict_pairs'])} conflict pairs; duration clip {meta['duration_clip_hours']}h; "
        f"{int(meta['n_random_baseline_seeds'])}-seed random baseline)."
    )

    cur_sim_tau = round(float(st.session_state["sim_tau"]), 2)
    p1, p2, p3 = st.columns(3)
    p1.button(
        "Naive Cutoff (tau = 0.50)",
        on_click=_set_tau,
        args=(0.50,),
        key="sim_tau_btn_050",
        width="stretch",
        type="primary" if abs(cur_sim_tau - 0.50) < 1e-6 else "secondary",
    )
    p2.button(
        "Balanced (tau = 0.20)",
        on_click=_set_tau,
        args=(0.20,),
        key="sim_tau_btn_020",
        width="stretch",
        type="primary" if abs(cur_sim_tau - 0.20) < 1e-6 else "secondary",
    )
    p3.button(
        "Practical Operating Point (tau = 0.15)",
        on_click=_set_tau,
        args=(0.15,),
        key="sim_tau_btn_015",
        width="stretch",
        type="primary" if abs(cur_sim_tau - 0.15) < 1e-6 else "secondary",
    )

    selected_tau = st.select_slider(
        "Dispatch Threshold (tau) — Drag or use presets above",
        options=tau_options,
        key="sim_tau",
        format_func=lambda x: f"{x:.2f}",
    )

    cg_pt = next(r for r in sweep if abs(float(r["tau"]) - selected_tau) < 1e-6)
    rnd_pt = next(r for r in rnd_sweep if abs(float(r["tau"]) - selected_tau) < 1e-6)

    cg_pct = float(cg_pt["conflicts_avoided_pct"])
    rnd_pct = float(rnd_pt["conflicts_avoided_pct"])
    cg_total_c = int(cg_pt["conflicts_avoided"]) + int(cg_pt["unmitigated_conflicts"])

    cg_delay = float(cg_pt["mean_delay_hours"])
    rnd_delay = float(rnd_pt["mean_delay_hours"])

    cg_hold = float(cg_pt["empirical_hold_rate"])
    rnd_hold = float(rnd_pt["empirical_hold_rate"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Conflicts Avoided",
        f"{cg_pct:.2f}%",
        delta=f"{cg_pct - rnd_pct:+.2f} pp vs Random ({rnd_pct:.1f}%)",
    )
    m1.caption(f"{int(cg_pt['conflicts_avoided'])}/{cg_total_c} concurrent conflicts")

    m2.metric(
        "Mean Queueing Delay",
        f"{cg_delay:.3f} h",
        delta=f"{cg_delay - rnd_delay:+.3f} h vs Random ({rnd_delay:.3f} h)",
        delta_color="inverse",
    )

    m3.metric("Empirical Hold Rate", f"{cg_hold:.2%}")
    m3.caption(f"{int(cg_pt['held_arrivals'])}/{int(cg_pt['eligible_arrivals'])} held | Random: {rnd_hold:.2%}")

    m4.metric(
        "False Delay Incidents",
        f"{int(cg_pt['false_delay_incidents'])}",
        delta=f"{int(cg_pt['false_delay_incidents']) - int(rnd_pt['false_delay_incidents']):+d} vs Random ({int(rnd_pt['false_delay_incidents'])})",
        delta_color="inverse",
    )

    fig = _plot_pareto_interactive(sweep, pareto, rnd_sweep, selected_tau)
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def _render_holdout_unavailable(missing: List[Path]) -> None:
    if missing:
        names = ", ".join(f"`{p.relative_to(REPO_ROOT).as_posix()}`" for p in missing)
        st.warning(
            f"The holdout inspector needs files that are generated locally and not committed: {names}. "
            "Create them with steps 2 and 3 of *Reproducing the Results* in the README."
        )
        st.code(
            ".venv/bin/python scripts/create_splits.py --input data/processed/labeled_pairs.parquet "
            "--output-dir data/splits --holdout-frac 0.20 --seed 42\n"
            "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/run_pipeline.py "
            "--train-dev data/splits/train_dev.parquet --holdout data/splits/holdout_test.parquet "
            "--snapshots-dir data/interim/repo_snapshots --output-dir outputs --evaluate-holdout --seed 42",
            language="bash",
        )
    else:
        st.warning(
            "No pair in data/splits/holdout_test.parquet has a holdout_test prediction in "
            "outputs/oof_predictions.parquet. Re-run scripts/run_pipeline.py with --evaluate-holdout."
        )


def main() -> None:
    st.markdown(INJECT_CSS, unsafe_allow_html=True)
    artifacts = load_summary_artifacts()
    # Tab 2 inputs are gitignored, so a fresh clone lacks them; check before the cached
    # loader so the header and Tabs 1 and 3 still render and nothing "missing" is cached.
    missing_holdout = _missing_holdout_inputs()
    holdout = None if missing_holdout else load_holdout_pairs()

    _render_header_strip(artifacts)

    tab1, tab2, tab3 = st.tabs([
        "Live Two-Prompt Sandbox",
        "Verified Holdout Inspector (Unseen Repos)",
        "SimPy Real-Stream Scheduler (2,035 Tasks)",
    ])
    with tab1:
        _render_sandbox_tab()
    with tab2:
        if holdout is None or holdout[0].empty:
            _render_holdout_unavailable(missing_holdout)
        else:
            merged_df, curated_ids, ordered_pair_ids = holdout
            _render_pair_inspector_tab(merged_df, curated_ids, ordered_pair_ids, artifacts)
    with tab3:
        _render_simpy_scheduler_tab(artifacts)


if __name__ == "__main__":
    main()
