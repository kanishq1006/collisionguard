#!/usr/bin/env python3
"""
CollisionGuard — Data-Driven Publication Plot Generator.

Reads ONLY saved artifacts from ``--outputs-dir`` (no synthetic equations,
no Beta noise, no hardcoded benchmark numbers) and exports PDF + PNG figures to
``--figures-dir``:
1. ``fig_pareto_tradeoff``       <- ``sim_sweep.json``
2. ``fig_calibration_reliability`` <- ``oof_predictions.parquet``
3. ``fig_evaluation_benchmarks``  <- ``pipeline_results.json`` (+ ``transfer_same_to_cross.json``)
4. ``fig_shap_taxonomy``          <- ``shap_by_taxonomy.json``
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from collisionguard.conflict.calibration import compute_expected_calibration_error

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("plot_results")

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 12.5,
        "axes.labelsize": 11,
        "legend.fontsize": 9.2,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": 150,
    }
)


def _save_figure(fig: plt.Figure, figures_dir: Path, stem: str, dpi: int = 300) -> Tuple[Path, Path]:
    """Save a matplotlib Figure as both PDF and PNG under figures_dir."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = figures_dir / f"{stem}.pdf"
    png_path = figures_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_pareto_tradeoff(outputs_dir: Path, figures_dir: Path, dpi: int = 300) -> bool:
    """Plot Delay vs Conflict Avoidance Rate Pareto frontier from sim_sweep.json."""
    sim_path = outputs_dir / "sim_sweep.json"
    data = _load_json(sim_path)
    if not data or not data.get("sweep"):
        logger.warning("Skipping fig_pareto_tradeoff: missing or empty %s", sim_path)
        return False

    sweep = data["sweep"]
    pareto = data.get("pareto_frontier", [])
    rnd = data.get("random_baseline_sweep", [])
    op_tau = (data.get("operating_point_tau_0_50") or {}).get("queue_scheduler")

    def _pct(entry: Dict[str, Any]) -> float:
        if "conflicts_avoided_pct" in entry:
            return float(entry["conflicts_avoided_pct"])
        return 100.0 * float(entry.get("conflict_avoidance_rate", 0.0))

    fig, ax = plt.subplots(figsize=(6.8, 4.6))

    sweep_x = [float(p.get("mean_delay_hours", 0.0)) for p in sweep]
    sweep_y = [_pct(p) for p in sweep]
    ax.plot(
        sweep_x,
        sweep_y,
        color="#2b6cb0",
        alpha=0.45,
        linewidth=1.5,
        marker="o",
        markersize=4,
        label="CollisionGuard Sweep (tau 0.00-1.00)",
    )

    if pareto:
        pareto_sorted = sorted(pareto, key=lambda p: float(p.get("mean_delay_hours", 0.0)))
        px = [float(p.get("mean_delay_hours", 0.0)) for p in pareto_sorted]
        py = [_pct(p) for p in pareto_sorted]
        ax.plot(
            px,
            py,
            color="#1a365d",
            linewidth=2.3,
            marker="D",
            markersize=5.5,
            label="Pareto-Optimal Frontier",
            zorder=4,
        )

    if rnd:
        rnd_sorted = sorted(rnd, key=lambda p: float(p.get("mean_delay_hours", 0.0)))
        rx = [float(p.get("mean_delay_hours", 0.0)) for p in rnd_sorted]
        ry = [_pct(p) for p in rnd_sorted]
        ax.plot(
            rx,
            ry,
            color="#718096",
            linestyle="--",
            linewidth=1.8,
            marker="s",
            markersize=4,
            label="Random Holding Baseline (SimPy 5-seed avg)",
            zorder=3,
        )

    op_015 = next((p for p in sweep if abs(float(p.get("tau", -1.0)) - 0.15) < 1e-6), None)
    op_020 = next((p for p in sweep if abs(float(p.get("tau", -1.0)) - 0.20) < 1e-6), None)

    if op_015 is not None:
        ox = float(op_015.get("mean_delay_hours", 0.0))
        oy = _pct(op_015)
        ax.scatter(
            [ox],
            [oy],
            color="#e53e3e",
            s=130,
            marker="*",
            zorder=6,
            label=f"Practical Operating Point (tau=0.15: {oy:.1f}% avoided, {ox:.2f}h)",
        )
        ax.annotate(
            f"tau=0.15\n({ox:.2f}h, {oy:.1f}%)",
            xy=(ox, oy),
            xytext=(10, -18),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#e53e3e", "alpha": 0.92},
            arrowprops={"arrowstyle": "->", "color": "#e53e3e", "lw": 1.0},
        )

    if op_020 is not None:
        ox2 = float(op_020.get("mean_delay_hours", 0.0))
        oy2 = _pct(op_020)
        ax.scatter(
            [ox2],
            [oy2],
            color="#dd6b20",
            s=75,
            marker="^",
            zorder=6,
            label=f"Balanced Point (tau=0.20: {oy2:.1f}% avoided, {ox2:.2f}h)",
        )
        ax.annotate(
            f"tau=0.20\n({ox2:.2f}h, {oy2:.1f}%)",
            xy=(ox2, oy2),
            xytext=(24, -14),
            textcoords="offset points",
            ha="left",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#dd6b20", "alpha": 0.9},
            arrowprops={"arrowstyle": "->", "color": "#dd6b20", "lw": 0.9},
        )

    if op_tau is not None:
        ox5 = float(op_tau.get("mean_delay_hours", 0.0))
        oy5 = _pct(op_tau)
        ax.scatter(
            [ox5],
            [oy5],
            facecolors="none",
            edgecolors="#4a5568",
            linewidths=1.6,
            s=70,
            marker="o",
            zorder=5,
            label=f"Naive Cutoff (tau={op_tau.get('tau', 0.5):.2f}: {oy5:.1f}%, {ox5:.2f}h)",
        )
        ax.annotate(
            f"tau=0.50 (naive)\n({ox5:.2f}h, {oy5:.1f}%)",
            xy=(ox5, oy5),
            xytext=(12, 10),
            textcoords="offset points",
            fontsize=7.8,
            color="#4a5568",
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#a0aec0", "alpha": 0.85},
            arrowprops={"arrowstyle": "->", "color": "#718096", "lw": 0.8},
        )

    ax.set_xlabel("Mean Queueing Delay per Task (hours)")
    ax.set_ylabel("Conflicts Avoided (%)")
    ax.set_title("Scheduling Delay vs. Conflict Avoidance Trade-off")
    ax.set_ylim(-3, 105)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()

    pdf_p, _ = _save_figure(fig, figures_dir, "fig_pareto_tradeoff", dpi=dpi)
    logger.info("Generated %s (+ .png)", pdf_p)
    return True


def _reliability_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """Compute binned mean predicted probability vs empirical positive rate."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    confs: List[float] = []
    accs: List[float] = []
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        if idx == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if np.any(mask):
            confs.append(float(np.mean(y_prob[mask])))
            accs.append(float(np.mean(y_true[mask])))
    return np.asarray(confs, dtype=float), np.asarray(accs, dtype=float)


def plot_calibration_reliability(outputs_dir: Path, figures_dir: Path, dpi: int = 300) -> bool:
    """Plot OOF Calibration Reliability & Precision-Recall curves from oof_predictions.parquet."""
    oof_path = outputs_dir / "oof_predictions.parquet"
    if not oof_path.exists():
        logger.warning("Skipping fig_calibration_reliability: missing %s", oof_path)
        return False

    df = pd.read_parquet(oof_path)
    if df.empty or "label" not in df.columns:
        logger.warning("Skipping fig_calibration_reliability: empty or missing label in %s", oof_path)
        return False

    # Strictly filter to train_dev OOF rows (matching outputs/pipeline_results.json)
    if "split" in df.columns:
        oof_mask = df["split"].isin(["oof", "train_dev_oof"])
        if oof_mask.any():
            df_plot = df[oof_mask].copy()
        elif (df["split"] != "holdout_test").any():
            df_plot = df[df["split"] != "holdout_test"].copy()
        else:
            df_plot = df.copy()
    else:
        df_plot = df.copy()

    y_true = df_plot["label"].to_numpy(dtype=int)
    if len(np.unique(y_true)) < 2:
        logger.warning("Skipping fig_calibration_reliability: single-class labels in %s", oof_path)
        return False

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.7))

    # Panel A: Reliability Diagram
    ax_rel = axes[0]
    ax_rel.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#718096", linewidth=1.3, label="Perfect Calibration")
    has_rel = False
    for col, label, color, marker in (
        ("prob_raw", "CollisionGuard (Uncalibrated)", "#dd6b20", "s"),
        ("prob_cal", "CollisionGuard (Isotonic Cal.)", "#2b6cb0", "o"),
    ):
        if col in df_plot.columns and df_plot[col].notna().all():
            probs = np.clip(df_plot[col].to_numpy(dtype=float), 0.0, 1.0)
            ece, _, _ = compute_expected_calibration_error(y_true, probs, n_bins=10)
            bx, by = _reliability_bins(y_true, probs, n_bins=10)
            ax_rel.plot(bx, by, color=color, marker=marker, linewidth=2.1, markersize=5.5, label=f"{label} (ECE={ece:.4f})")
            has_rel = True

    if not has_rel:
        plt.close(fig)
        logger.warning("Skipping fig_calibration_reliability: no prob_raw/prob_cal columns in %s", oof_path)
        return False

    ax_rel.set_xlabel("Mean Predicted Conflict Probability", fontsize=11.5)
    ax_rel.set_ylabel("Empirical Conflict Frequency", fontsize=11.5)
    ax_rel.set_title("OOF Reliability Diagram", fontsize=13)
    ax_rel.set_xlim(-0.02, 1.02)
    ax_rel.set_ylim(-0.02, 1.02)
    ax_rel.grid(True, linestyle=":", alpha=0.55)
    ax_rel.legend(loc="upper left", frameon=True, fontsize=9.2)

    # Panel B: Precision-Recall Curve
    ax_pr = axes[1]
    base_rate = float(np.mean(y_true))
    ax_pr.axhline(base_rate, linestyle="--", color="#a0aec0", linewidth=1.3, label=f"No-Skill Base Rate ({base_rate:.4f})")
    pr_candidates = [
        ("prob_cal", "CollisionGuard (Cal.)", "#2b6cb0", "-"),
        ("prob_logreg", "Logistic Regression", "#38a169", "-."),
        ("prob_single_stage", "Single-Stage No-Footprint", "#805ad5", ":"),
        ("prob_bm25", "BM25 Overlap Heuristic", "#dd6b20", "--"),
    ]
    for col, label, color, ls in pr_candidates:
        if col in df_plot.columns and df_plot[col].notna().all():
            probs = np.clip(df_plot[col].to_numpy(dtype=float), 0.0, 1.0)
            prec, rec, _ = precision_recall_curve(y_true, probs)
            ap = average_precision_score(y_true, probs)
            ax_pr.plot(rec, prec, color=color, linestyle=ls, linewidth=2.0, label=f"{label} (PR-AUC={ap:.4f})")

    ax_pr.set_xlabel("Recall", fontsize=11.5)
    ax_pr.set_ylabel("Precision", fontsize=11.5)
    ax_pr.set_title("OOF Precision-Recall Trade-off", fontsize=13)
    ax_pr.set_xlim(-0.02, 1.02)
    ax_pr.set_ylim(-0.02, 1.05)
    ax_pr.grid(True, linestyle=":", alpha=0.55)
    ax_pr.legend(loc="upper right", frameon=True, fontsize=9.2)

    fig.tight_layout()
    pdf_p, _ = _save_figure(fig, figures_dir, "fig_calibration_reliability", dpi=dpi)
    logger.info("Generated %s (+ .png)", pdf_p)
    return True


def _extract_metric_series(
    stage2_dict: Dict[str, Any],
    metric_key: str,
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    """Extract ordered model names, point estimates, and lower/upper error deltas."""
    names: List[str] = []
    pts: List[float] = []
    err_lo: List[float] = []
    err_hi: List[float] = []
    for model_name, metrics in stage2_dict.items():
        if not isinstance(metrics, dict) or metric_key not in metrics:
            continue
        entry = metrics[metric_key]
        if not isinstance(entry, dict) or "point" not in entry:
            continue
        pt = float(entry["point"])
        lo = float(entry.get("ci_low", pt))
        hi = float(entry.get("ci_high", pt))
        names.append(model_name)
        pts.append(pt)
        err_lo.append(max(0.0, pt - lo))
        err_hi.append(max(0.0, hi - pt))
    return names, np.asarray(pts), np.asarray(err_lo), np.asarray(err_hi)


def plot_evaluation_benchmarks(outputs_dir: Path, figures_dir: Path, dpi: int = 300) -> bool:
    """Plot PR-AUC and ROC-AUC benchmarks with 95% CIs from pipeline_results.json."""
    res_path = outputs_dir / "pipeline_results.json"
    data = _load_json(res_path)
    if not data:
        logger.warning("Skipping fig_evaluation_benchmarks: missing %s", res_path)
        return False

    stage2 = data.get("stage2_oof") or (data.get("holdout_test") or {}).get("stage2")
    if not stage2:
        logger.warning("Skipping fig_evaluation_benchmarks: no stage2 benchmark results in %s", res_path)
        return False

    pr_names, pr_pts, pr_lo, pr_hi = _extract_metric_series(stage2, "pr_auc")
    roc_names, roc_pts, roc_lo, roc_hi = _extract_metric_series(stage2, "roc_auc")
    if not pr_names and not roc_names:
        logger.warning("Skipping fig_evaluation_benchmarks: missing pr_auc/roc_auc entries in %s", res_path)
        return False

    fig, axes = plt.subplots(1, 2, figsize=(11.6, max(4.2, 0.48 * max(len(pr_names), len(roc_names)) + 1.5)))

    panels = [
        (axes[0], pr_names, pr_pts, pr_lo, pr_hi, "PR-AUC (with 95% Cluster-Bootstrap CI)", "#2b6cb0"),
        (axes[1], roc_names, roc_pts, roc_lo, roc_hi, "ROC-AUC (with 95% Cluster-Bootstrap CI)", "#2f855a"),
    ]
    for ax, names, pts, lo, hi, title, color in panels:
        if not names:
            ax.set_visible(False)
            continue
        order = np.argsort(pts)
        y_pos = np.arange(len(names))
        ordered_names = [names[i] for i in order]
        ordered_pts = pts[order]
        ordered_err = np.vstack([lo[order], hi[order]])

        bar_colors = [
            "#1a365d" if "CollisionGuard" in n else ("#718096" if ("Oracle" in n or "Post-Exec" in n) else color)
            for n in ordered_names
        ]
        ax.barh(y_pos, ordered_pts, xerr=ordered_err, color=bar_colors, alpha=0.88, capsize=3.5, ecolor="#1a202c")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(ordered_names, fontsize=10.5)
        ax.set_xlim(0.0, min(1.08, max(1.0, float(np.max(ordered_pts + hi[order])) + 0.08)))
        ax.set_xlabel("Score", fontsize=11.5)
        ax.set_title(title, fontsize=12.5)
        ax.grid(True, axis="x", linestyle=":", alpha=0.55)
        for idx, val in enumerate(ordered_pts):
            ax.text(val + float(ordered_err[1, idx]) + 0.012, idx, f"{val:.3f}", va="center", fontsize=9.5)

    # Annotate transfer score in suptitle if transfer_same_to_cross.json is available.
    transfer_data = _load_json(outputs_dir / "transfer_same_to_cross.json")
    subtitle = ""
    if transfer_data and transfer_data.get("status") == "completed":
        cg_cal = (transfer_data.get("metrics") or {}).get("CollisionGuard (Cal.)") or {}
        if "pr_auc" in cg_cal:
            subtitle = f" | Same->Cross Transfer PR-AUC={cg_cal['pr_auc']['point']:.3f}"

    fig.suptitle(f"CollisionGuard Evaluation Benchmarks{subtitle}", fontsize=13, y=1.02)
    fig.tight_layout()
    pdf_p, _ = _save_figure(fig, figures_dir, "fig_evaluation_benchmarks", dpi=dpi)
    logger.info("Generated %s (+ .png)", pdf_p)
    return True


def plot_shap_taxonomy(outputs_dir: Path, figures_dir: Path, dpi: int = 300) -> bool:
    """Plot taxonomy-stratified mean |SHAP| feature importance from shap_by_taxonomy.json."""
    shap_path = outputs_dir / "shap_by_taxonomy.json"
    data = _load_json(shap_path)
    if not data:
        logger.warning("Skipping fig_shap_taxonomy: missing %s", shap_path)
        return False

    valid_cats = [
        cat
        for cat, info in data.items()
        if isinstance(info, dict) and int(info.get("count", 0)) > 0 and info.get("mean_abs_shap")
    ]
    if not valid_cats:
        logger.warning("Skipping fig_shap_taxonomy: no populated taxonomy SHAP entries in %s", shap_path)
        return False

    # Collect features ordered by global mean |SHAP| descending.
    all_feats = sorted({feat for cat in valid_cats for feat in data[cat]["mean_abs_shap"].keys()})
    mat = np.zeros((len(all_feats), len(valid_cats)), dtype=float)
    for j, cat in enumerate(valid_cats):
        shap_map = data[cat]["mean_abs_shap"]
        for i, feat in enumerate(all_feats):
            mat[i, j] = float(shap_map.get(feat, 0.0))

    row_order = np.argsort(np.mean(mat, axis=1))[::-1]
    top_k = min(12, len(all_feats))
    row_order = row_order[:top_k]
    mat = mat[row_order]
    feats_sorted = [all_feats[i] for i in row_order]

    fig, ax = plt.subplots(figsize=(max(6.8, 1.45 * len(valid_cats) + 2.5), max(4.2, 0.42 * len(feats_sorted) + 1.4)))
    im = ax.imshow(mat, aspect="auto", cmap="YlGnBu")
    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label("Mean |SHAP Value|")

    col_labels = [f"{cat}\n(n={int(data[cat]['count'])})" for cat in valid_cats]
    ax.set_xticks(np.arange(len(valid_cats)))
    ax.set_xticklabels(col_labels)
    ax.set_yticks(np.arange(len(feats_sorted)))
    ax.set_yticklabels(feats_sorted)
    ax.set_title("Taxonomy-Stratified Feature Attribution (TreeSHAP)")

    vmax = float(np.max(mat)) if mat.size else 1.0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_color = "white" if val > 0.55 * vmax else "#1a202c"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=txt_color, fontsize=8)

    fig.tight_layout()
    pdf_p, _ = _save_figure(fig, figures_dir, "fig_shap_taxonomy", dpi=dpi)
    logger.info("Generated %s (+ .png)", pdf_p)
    return True


def generate_all_figures(
    outputs_dir: str | Path = "outputs",
    figures_dir: str | Path = "reports/figures",
    dpi: int = 300,
) -> Dict[str, bool]:
    """Generate all available publication figures strictly from saved outputs."""
    out_p = Path(outputs_dir)
    fig_p = Path(figures_dir)
    status = {
        "fig_pareto_tradeoff": plot_pareto_tradeoff(out_p, fig_p, dpi=dpi),
        "fig_calibration_reliability": plot_calibration_reliability(out_p, fig_p, dpi=dpi),
        "fig_evaluation_benchmarks": plot_evaluation_benchmarks(out_p, fig_p, dpi=dpi),
        "fig_shap_taxonomy": plot_shap_taxonomy(out_p, fig_p, dpi=dpi),
    }
    return status


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate CollisionGuard publication plots strictly from saved outputs."
    )
    parser.add_argument(
        "--outputs-dir",
        type=str,
        default="outputs",
        help="Directory containing saved pipeline/sim/transfer outputs (default: outputs)",
    )
    parser.add_argument(
        "--figures-dir",
        type=str,
        default="reports/figures",
        help="Output directory for PDF and PNG figures (default: reports/figures)",
    )
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution DPI")
    args = parser.parse_args()

    status = generate_all_figures(
        outputs_dir=args.outputs_dir,
        figures_dir=args.figures_dir,
        dpi=args.dpi,
    )
    generated = [k for k, v in status.items() if v]
    skipped = [k for k, v in status.items() if not v]
    print(f"Generated {len(generated)} figures in {args.figures_dir}: {generated}")
    if skipped:
        print(f"Skipped {len(skipped)} figures (missing inputs): {skipped}")


if __name__ == "__main__":
    main()
