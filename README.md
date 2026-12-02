# CollisionGuard

**Forecasting Merge Conflicts Between Parallel Coding-Agent Tasks Before Execution**

CSE 572 (Data Mining), Arizona State University | Group 29

Artifacts: [Final Report (5-Page ACM SIGKDD PDF)](reports/final_report.pdf) | [Publication Figures](reports/figures/) | [Interactive Demo App](app.py)

---

## Team Members

| Member | Email | Primary Workstreams |
| --- | --- | --- |
| **Siddanagouda Patil** | `spati193@asu.edu` | Live `git merge-tree` batch replay pipeline, conflict taxonomy classifier, pre-$t_0$ repository snapshot extraction, end-to-end pipeline integration, and runtime caching. |
| **Mitansh Maheshwari** | `mmahesh9@asu.edu` | 20% unseen-repository holdout and temporal splitting utilities, Stage 1 hybrid localization and `FootprintRanker` features (30d/90d churn and pairwise FP-Growth co-change), Stage 2 monotonic LightGBM with nested OOF isotonic calibration, Leakage Audit Harness, ablations, taxonomy-grouped TreeSHAP analysis, and result figures. |
| **Kanishq Upadhyay** | `kupadhy9@asu.edu` | DuckDB AIDev ingestion schema, ranking metrics and 1,000-resample repository-cluster bootstrap CIs, baseline models (Logistic Regression, Single-Stage No-Footprint, True Footprint Oracle, and regularized Owhadi-Kareshk Post-Exec), repository-isolated SimPy queue scheduler with matched Random Holding Baseline, and Same-to-Cross-Agent transfer evaluation. |

---

## Overview

CollisionGuard predicts merge conflicts between concurrent AI coding-agent tasks strictly before execution ($T_{\text{issue}} \le T_{\text{open}}$, denoted $t_0$) using only pre-$t_0$ natural-language issue text and commit history, then serializes only high-risk tasks in a repository-isolated SimPy queue.

- **Stage 1 (Pre-$t_0$ Localization):** Hybrid BM25 + `all-MiniLM-L6-v2` RRF retrieval, pre-$t_0$ 30d/90d churn, pairwise FP-Growth co-change rules, and LightGBM LambdaMART (`FootprintRanker`).
- **Stage 2 (Risk & Calibration):** Monotonic LightGBM over 9 pairwise overlap and scheduling features, calibrated via nested out-of-fold (OOF) isotonic regression.
- **Stage 3 (Queue Gating):** Repository-isolated SimPy discrete-event scheduler evaluated against a matched 5-seed Random Holding Baseline.

---

## Key Results Summary

Evaluated on `hao-li/AIDev` v5 (`1,936` valid replayed pairs across `370` repositories; `19.21%` conflict rate; `24.39%` cross-agent vs. `9.32%` same-agent; `18.55%` manifest collisions):

| Evaluation | Scope | Key Metrics |
| --- | --- | --- |
| **Stage 1 Locked 20% Holdout** | `404` tasks across `74` unseen repos | `0.5594` Hit@10, `0.6658` Hit@50, `0.3774` MRR |
| **Stage 2 Locked 20% Holdout (Calibrated)** | `398` pairs across `74` unseen repos | `0.6380` ROC-AUC, `0.2861` PR-AUC, `0.0522` ECE (Raw PR-AUC: `0.2912`) |
| **Chronological Temporal Test (Raw)** | `387` latest pairs (`115` repos) | `0.6075` ROC-AUC, `0.3367` PR-AUC |
| **Leakage Audit (Clean vs. Contaminated)** | `1,538` `train_dev` pairs, Top-$K=50$ | `+0.1933` binary Hit@50 inflation, `+0.1690` Recall@50 inflation, `+0.0277` Stage 2 PR-AUC inflation (`zero_leakage_verified = true`) |
| **SimPy Real-Stream Scheduling (`tau = 0.15`)** | `2,035` tasks across `370` repos | `82.35%` conflicts avoided (`70/85`) at `3.250h` mean delay vs. Matched Random `41.97%` at `4.240h` (`tau = 0.20`: `43.82%` at `1.949h`; naive `tau = 0.50`: `0.00%` at `0.020h`) |

---

## Repository Structure

```text
collisionguard/
├── app.py                            # 3-tab offline Streamlit interactive demo
├── pyproject.toml                    # Python package configuration and dependencies
├── README.md                         # Project documentation and reproduction guide
├── .github/workflows/ci.yml          # Automated pytest workflow
├── src/collisionguard/
│   ├── data/                         # DuckDB AIDev ingestion, temporal checks, git merge-tree replay
│   ├── localization/                 # BM25 + MiniLM retrieval, FP-Growth co-change, FootprintRanker
│   ├── conflict/                     # Pairwise overlap features, monotonic LightGBM, isotonic calibration
│   ├── eval/                         # Group/temporal splits, baselines, cluster bootstrap, TreeSHAP, leakage audit
│   └── sim/                          # Repository-isolated SimPy scheduler and Pareto sweep
├── scripts/
│   ├── ingest_aidev.py               # Stream hao-li/AIDev v5 tables and build candidate pairs
│   ├── run_merge_replay.py           # Checkpointed 3-way git merge-tree replay & pre-t0 snapshots
│   ├── create_splits.py              # Generate 80/20 unseen-repo holdout & split_manifest.json
│   ├── run_pipeline.py               # 5-fold CV, locked holdout evaluation, and TreeSHAP
│   ├── run_leakage_audit.py          # Clean vs. post-execution contaminated leakage audit
│   ├── run_ablations.py              # Stage 1 path-masking, retrieval source, & Stage 2 ablations
│   ├── run_simulation.py             # SimPy queue simulation & 5-seed random baseline sweep
│   ├── run_transfer.py               # Same-to-Cross-Agent and optional CooperBench transfer
│   ├── plot_results.py               # Publication PDF/PNG figure generator
│   └── export_demo_models.py         # Export trained Stage 1 + Stage 2 bundle for app.py Tab 1
├── tests/                            # Unit and integration tests (52 tests)
├── outputs/                          # Committed real-data JSON summaries and OOF/holdout predictions
├── reports/                          # ACM SIGKDD LaTeX report (final_report.tex/.pdf) & figures/
└── data/splits/split_manifest.json   # Frozen split counts and zero-overlap verification
```

Raw Hugging Face Parquets, cloned repositories, split Parquets (`*.parquet`), checkpoints (`*.jsonl`), local embedding caches (`data/interim/emb_cache/`), and exported demo model bundles (`data/interim/demo_models/`) are excluded via `.gitignore` and generated locally during reproduction.

---

## Setup & Verification

Prerequisites: Python `>= 3.10` and Git `2.38+` (with `git merge-tree --write-tree` support).

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -e ".[dev]"
.venv/bin/pip install streamlit
```

Run the 52 unit and integration tests offline:

```bash
HF_HUB_OFFLINE=1 .venv/bin/pytest -v
```

---

## Interactive Offline Demo (Streamlit)

The offline demo (`app.py`) provides three interactive tabs backed strictly by local repository data:

- **Tab 1 (Live Two-Prompt Sandbox):** Runs the trained Stage 1 + Stage 2 models offline on any two custom prompts anchored to a real unseen holdout repository snapshot, with two one-click presets (`HOLD` vs. `DISPATCH`).
- **Tab 2 (Verified Holdout Inspector):** Inspects real unseen-repository pairs from `data/splits/holdout_test.parquet` with 3 curated examples and a `Reveal Actual git merge-tree Ground Truth` toggle.
- **Tab 3 (SimPy Real-Stream Scheduler):** Interactive threshold presets (`tau = 0.50`, `0.20`, `0.15`) comparing CollisionGuard against the matched 5-seed Random Holding Baseline across `2,035` tasks.

Launch instructions:

1. Export the local Stage 1 + Stage 2 demo bundle once (required for Tab 1 live inference):
   ```bash
   HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 COLLISIONGUARD_EMB_CACHE_DIR=data/interim/emb_cache .venv/bin/python scripts/export_demo_models.py
   ```
2. Launch Streamlit offline:
   ```bash
   HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 COLLISIONGUARD_EMB_CACHE_DIR=data/interim/emb_cache .venv/bin/streamlit run app.py
   ```

Tabs 2 and 3 work even without running Step 1 as long as `data/splits/holdout_test.parquet` and `outputs/` exist.

---

## Reproducing the Results

### Option A: Fast Verification (Committed Outputs, Figures & Report)

1. **Run the unit test suite (52 passed):**
   ```bash
   HF_HUB_OFFLINE=1 .venv/bin/pytest -v
   ```
2. **Re-render all 4 publication figures from committed `outputs/*.json`:**
   ```bash
   .venv/bin/python scripts/plot_results.py --outputs-dir outputs --figures-dir reports/figures
   ```
3. **Recompile the 5-page ACM SIGKDD report:**
   ```bash
   cd reports && tectonic final_report.tex
   ```
   (Or with TeX Live: `cd reports && pdflatex final_report && bibtex final_report && pdflatex final_report && pdflatex final_report`.)

### Option B: Full End-to-End Pipeline (From Scratch)

Note: Steps 1 and 2 require network access (Hugging Face Hub for raw AIDev tables and GitHub for blobless bare clones), while Steps 3 through 6 run fully offline with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

1. **Ingest `hao-li/AIDev` v5 tables and build candidate pairs:**
   ```bash
   .venv/bin/python scripts/ingest_aidev.py --local-raw-dir data/raw/aidev --output-dir data/interim
   ```
2. **Run headless 3-way `git merge-tree` replay and pre-$t_0$ snapshot extraction:**
   ```bash
   .venv/bin/python scripts/run_merge_replay.py --input data/interim/candidate_pairs.parquet --checkpoint-path data/interim/replay_checkpoint.jsonl --output data/processed/labeled_pairs.parquet --snapshot-dir data/interim/repo_snapshots --skip-existing --workers 4
   ```
3. **Freeze the 80/20 repo-disjoint holdout and chronological temporal split manifest:**
   ```bash
   .venv/bin/python scripts/create_splits.py --input data/processed/labeled_pairs.parquet --output-dir data/splits --holdout-frac 0.20 --seed 42
   ```
4. **Run 5-fold `RepositoryGroupKFold` CV + locked 20% holdout evaluation + TreeSHAP:**
   ```bash
   HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/run_pipeline.py --train-dev data/splits/train_dev.parquet --holdout data/splits/holdout_test.parquet --snapshots-dir data/interim/repo_snapshots --output-dir outputs --evaluate-holdout --seed 42
   ```
5. **Run chronological temporal evaluation, leakage audit, ablations, SimPy queue sweep, and Same-to-Cross-Agent transfer:**
   ```bash
   # Chronological temporal split (earliest 80% -> latest 20%) via TemporalTrainTestSplit
   .venv/bin/python -c "import pandas as pd; from collisionguard.eval.split import TemporalTrainTestSplit; df = pd.read_parquet('data/processed/labeled_pairs.parquet'); tr, te = TemporalTrainTestSplit(test_frac=0.20).split_data(df[df['is_valid'] == True].reset_index(drop=True)); tr.to_parquet('data/splits/temporal_train.parquet', index=False); te.to_parquet('data/splits/temporal_test.parquet', index=False)"
   HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/run_pipeline.py --train-dev data/splits/temporal_train.parquet --holdout data/splits/temporal_test.parquet --snapshots-dir data/interim/repo_snapshots --output-dir outputs/temporal --evaluate-holdout --seed 42

   # Leakage audit, ablations, SimPy Pareto sweep, and Same-to-Cross-Agent transfer
   HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/run_leakage_audit.py --input data/splits/train_dev.parquet --snapshots-dir data/interim/repo_snapshots --output-dir outputs --top-k 50 --seed 42
   HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/run_ablations.py --input data/splits/train_dev.parquet --snapshots-dir data/interim/repo_snapshots --output-dir outputs --n-splits 5 --seed 42
   .venv/bin/python scripts/run_simulation.py --eval-pairs outputs/oof_predictions.parquet --output outputs/sim_sweep.json --prob-col prob_cal --seed 42
   HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/run_transfer.py --train-pairs data/splits/train_dev.parquet --extra-pairs data/splits/holdout_test.parquet --snapshots-dir data/interim/repo_snapshots --output-dir outputs --n-splits 5 --n-bootstrap 1000 --seed 42
   ```
6. **Regenerate publication figures and export the demo model bundle:**
   ```bash
   .venv/bin/python scripts/plot_results.py --outputs-dir outputs --figures-dir reports/figures
   HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/export_demo_models.py --train-dev data/splits/train_dev.parquet --holdout data/splits/holdout_test.parquet --snapshots-dir data/interim/repo_snapshots
   ```

---

## Dataset Citation & Generative AI Disclosure

- **Dataset Citation:** Hao Li, Haoxiang Zhang, and Ahmed E. Hassan. 2026. *AIDev: Studying AI Coding Agents on GitHub (Dataset Release `hao-li/AIDev` v5; 361,296 AIDev-pop PRs across 25,403 repositories).* Proceedings of the 23rd IEEE/ACM International Conference on Mining Software Repositories (MSR '26), `arXiv:2602.09185`.
- **Generative AI Disclosure:** In compliance with course academic integrity policy, the authors used Claude (Anthropic) and Gemini (Google) as assistive tools for refactoring boilerplate, test scaffolding, and LaTeX formatting. All experimental pipelines, feature engineering, model runs, and numeric results in `outputs/*.json` and `reports/figures/*.pdf` were independently executed and verified by the authors.
