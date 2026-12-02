"""Regression tests for fresh-clone and edge-case failures: package imports, single-repo
bootstrap summaries, CLI input guards, and the Streamlit demo without local data."""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

SINGLE_REPO = ["https://github.com/org/only-repo"] * 6
Y_SINGLE = np.array([1, 0, 1, 0, 0, 1])


@pytest.mark.parametrize("module", ["collisionguard.sim", "collisionguard.sim.scheduler", "collisionguard.eval.metrics"])
def test_module_imports_in_fresh_interpreter(module):
    # Other test files import collisionguard.eval first, which hid a circular import that made
    # a bare `import collisionguard.sim` fail. A subprocess starts with an empty module cache.
    proc = subprocess.run([sys.executable, "-c", f"import {module}"], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_paired_bootstrap_single_cluster_returns_numbers_only():
    from collisionguard.eval.metrics import paired_cluster_bootstrap_test

    res = paired_cluster_bootstrap_test(Y_SINGLE, np.linspace(0.9, 0.1, 6), np.full(6, 0.5), SINGLE_REPO)
    assert set(res) == {"delta", "ci_low", "ci_high", "p_value"}
    assert all(isinstance(v, float) for v in res.values())
    assert res["p_value"] == 1.0


def test_summarize_model_predictions_single_repo_does_not_crash():
    from run_pipeline import _summarize_model_predictions

    preds = {"BM25 Heuristic": np.full(6, 0.5), "CollisionGuard (Cal.)": np.linspace(0.9, 0.1, 6)}
    out = _summarize_model_predictions(Y_SINGLE, SINGLE_REPO, preds, n_bootstrap=20, seed=0)
    assert out["CollisionGuard (Cal.)"]["paired_pr_auc_vs_bm25"]["p_value"] == 1.0


@pytest.mark.parametrize(
    "script, input_flag",
    [
        ("run_pipeline", "--train-dev"),
        ("run_ablations", "--input"),
        ("run_leakage_audit", "--input"),
        ("run_transfer", "--train-pairs"),
    ],
)
def test_missing_input_errors_instead_of_synthetic_fallback(script, input_flag, tmp_path, monkeypatch, capsys):
    # These scripts used to fall back to synthetic data silently and overwrite outputs/.
    module = importlib.import_module(script)
    out_dir = tmp_path / "out"
    argv = [f"{script}.py", input_flag, str(tmp_path / "missing.parquet"), "--output-dir", str(out_dir)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
    assert "does not exist" in capsys.readouterr().err
    assert not out_dir.exists()


def test_evaluate_holdout_requires_existing_holdout(tmp_path, monkeypatch, capsys):
    import run_pipeline

    train = tmp_path / "train.parquet"
    train.write_bytes(b"")  # only existence is checked before the holdout guard
    argv = [
        "run_pipeline.py",
        "--train-dev", str(train),
        "--holdout", str(tmp_path / "missing.parquet"),
        "--evaluate-holdout",
        "--output-dir", str(tmp_path / "out"),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        run_pipeline.main()
    assert exc.value.code == 2
    assert "--evaluate-holdout" in capsys.readouterr().err


def test_demo_app_renders_on_fresh_clone(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    import matplotlib
    from streamlit.testing.v1 import AppTest

    # AppTest runs the script in a worker thread; an interactive backend (TkAgg on Windows)
    # then errors on teardown. Headless Agg matches what `streamlit run` and plot_results.py use.
    matplotlib.use("Agg")

    # Rebuild only what a fresh clone has: app.py, committed outputs/*.json and the split manifest.
    shutil.copy(REPO_ROOT / "app.py", tmp_path / "app.py")
    shutil.copytree(REPO_ROOT / "outputs", tmp_path / "outputs", ignore=shutil.ignore_patterns("*.parquet", "synthetic"))
    (tmp_path / "data" / "splits").mkdir(parents=True)
    shutil.copy(REPO_ROOT / "data/splits/split_manifest.json", tmp_path / "data/splits/split_manifest.json")
    # app.py calls os.environ.setdefault; registering the keys lets monkeypatch restore them afterwards.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    at = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=120).run()

    assert not at.exception, [e.value for e in at.exception]
    warnings = " ".join(str(w.value) for w in at.warning)
    assert "holdout_test.parquet" in warnings and "oof_predictions.parquet" in warnings
    assert "demo model bundle not found" in warnings
    metric_labels = [m.label for m in at.metric]
    assert "Conflicts Avoided" in metric_labels  # Tab 3 rendered from committed outputs/sim_sweep.json
