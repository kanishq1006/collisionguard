# CollisionGuard

Forecasting Merge Conflicts Between Parallel Coding-Agent Tasks Before Execution

CSE 572 (Data Mining), Arizona State University | Group 29

Artifacts: [Final Report (PDF)](reports/final_report.pdf) | [Publication Figures](reports/figures/) | [Interactive Demo App](app.py)

---

## Team Members

| Member | Email | Primary Workstreams |
| --- | --- | --- |
| **Siddanagouda Patil** | `spati193@asu.edu` | Live `git merge-tree` batch replay pipeline, conflict taxonomy classifier, pre-t0 repository snapshot extraction, Stage 2 monotonic LightGBM risk modeling and nested OOF isotonic calibration, end-to-end pipeline orchestration and runtime caching, automated pytest/CI suite, and the 3-tab offline Streamlit demo with model exporter. |
| **Mitansh Maheshwari** | `mmahesh9@asu.edu` | 20% unseen-repository holdout and temporal split utilities, Stage 1 hybrid BM25 + MiniLM localization and `FootprintRanker` features (30d/90d churn and pairwise FP-Growth co-change), Leakage Audit Harness, ablation suite, taxonomy-grouped TreeSHAP analysis, and publication figures. |
| **Kanishq Upadhyay** | `kupadhy9@asu.edu` | DuckDB AIDev ingestion schema, ranking metrics and 1,000-resample repository-cluster bootstrap CIs, baseline models (Logistic Regression, Single-Stage No-Footprint, True Footprint Oracle, and regularized Owhadi-Kareshk Post-Exec), repository-isolated SimPy queue scheduler with matched Random Holding Baseline, and Same-to-Cross-Agent transfer evaluation. |

---

## Overview

CollisionGuard predicts whether two concurrent coding-agent tasks will produce a merge conflict strictly before execution (`T_issue <= T_open`, denoted `t0`), using only natural-language issue text and pre-t0 repository history so high-risk tasks can be serialized before spending compute.

- **Stage 1 (Localization):** Combines BM25 lexical matching and `all-MiniLM-L6-v2` embeddings via Reciprocal Rank Fusion, pre-t0 30d/90d file churn, and pairwise FP-Growth co-change features ranked by LightGBM LambdaMART (`FootprintRanker`).
- **Stage 2 (Risk & Calibration):** Aggregates pairwise file overlap and scheduling context with monotonic LightGBM and calibrates conflict probabilities via nested out-of-fold (OOF) isotonic regression.
- **Stage 3 (Queue Gating):** Runs a repository-isolated SimPy discrete-event scheduler that serializes incoming tasks exceeding risk threshold `tau`, evaluated against a matched 5-seed Random Holding Baseline.

```mermaid
%%{init: {'wrappingWidth': 650, 'flowchart': {'htmlLabels': false, 'wrappingWidth': 650, 'nodeSpacing': 40, 'rankSpacing': 35}}}%%
flowchart TD
    A["Pre-t0 Inputs (T_issue <= T_open)<br/>Issue Text (Tasks A & B) + Pre-t0 File Tree & Commit History"]
    B["Stage 1: Pre-t0 Localization<br/>BM25 + all-MiniLM-L6-v2 (RRF), 30d/90d Churn, FP-Growth Co-Change, LambdaMART"]
    C["Stage 2: Risk Modeling & Calibration<br/>9 Pairwise Overlap & Context Features -> Monotonic LightGBM + Nested OOF Isotonic Calibration"]
    D{"Stage 3: SimPy<br/>Repo-Isolated Gate<br/>Calibrated Risk<br/>P_cal >= tau (0.15)?"}
    E["HOLD Task B<br/>Serialize until active conflicting task finishes"]
    F["DISPATCH in Parallel<br/>Execute concurrently with zero delay"]

    A --> B --> C --> D
    D -- "Yes (High Risk)" --> E
    D -- "No (Low Risk)" --> F
```

---

## Key Results Summary

Cohort: `hao-li/AIDev` v5 (1,936 valid replayed pairs across 370 repos; 19.21% overall conflict rate; 24.39% cross-agent vs. 9.32% same-agent; 18.55% manifest collisions).

| Evaluation | Scope | Key Metrics |
| --- | --- | --- |
| Stage 1 Locked Holdout | 404 tasks, 74 unseen repos | `0.5594` Hit@10, `0.6658` Hit@50, `0.3774` MRR |
| Stage 2 Locked Holdout (Calibrated) | 398 pairs, 74 unseen repos | `0.6380` ROC-AUC, `0.2861` PR-AUC, `0.0522` ECE (Raw PR-AUC: `0.2912`) |
| Chronological Temporal Test (Raw) | 387 latest pairs, 115 repos | `0.6075` ROC-AUC, `0.3367` PR-AUC |
| Leakage Audit | 1,538 `train_dev` pairs, Top-K=50 | `+0.1933` binary Hit@50, `+0.1690` Recall@50, `+0.0277` Stage 2 PR-AUC (`zero_leakage_verified = true`) |
| SimPy Real-Stream (`tau = 0.15`) | 2,035 tasks, 370 repos | `82.35%` conflicts avoided (`70/85`) at `3.250h` delay vs. Matched Random `41.97%` at `4.240h` (`tau = 0.20`: `43.82%` at `1.949h`; naive `tau = 0.50`: `0.00%` at `0.020h`) |

---

## Repository Structure

```text
collisionguard/
├── app.py
├── pyproject.toml
├── .github/workflows/ci.yml
├── src/collisionguard/
├── scripts/
├── tests/
├── outputs/
├── reports/
└── data/splits/split_manifest.json
```

Raw Hugging Face tables, bare git clones, split Parquets, JSONL replay checkpoints, local embedding caches, and exported demo bundles under `data/` are excluded via `.gitignore` and generated locally during reproduction.

---

## Setup

Prerequisites: `Python 3.10+` and `Git 2.38+` (with `git merge-tree --write-tree` support).

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip && .venv/bin/pip install -e ".[dev]" streamlit
# One-time download of the all-MiniLM-L6-v2 encoder (~90 MB) so the offline runs below can load it
.venv/bin/python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
HF_HUB_OFFLINE=1 .venv/bin/pytest -v
```

Without the cached encoder, `HF_HUB_OFFLINE=1` makes the retrieval tests fail with `OSError`. On Windows, use `.venv\Scripts\` in place of `.venv/bin/`, and in PowerShell set variables with `$env:HF_HUB_OFFLINE = "1"` before the command.

---

## Interactive Offline Demo

The Streamlit app ([`app.py`](app.py)) provides three interactive tabs backed strictly by local data and exported models:

- **Tab 1 (Live Two-Prompt Sandbox):** Executes the trained Stage 1 and Stage 2 pipeline offline on two custom issue prompts anchored to an unseen holdout repository snapshot, with one-click presets for `HOLD` vs. `DISPATCH`.
- **Tab 2 (Verified Holdout Inspector):** Explores real unseen-repository pairs from `data/splits/holdout_test.parquet` with curated examples and a toggle to reveal actual `git merge-tree` outcomes.
- **Tab 3 (SimPy Real-Stream Scheduler):** Adjusts the dispatch threshold across the 2,035-task replay stream (`tau = 0.50`, `0.20`, `0.15`) against the matched 5-seed Random Holding Baseline.

Launch offline:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 COLLISIONGUARD_EMB_CACHE_DIR=data/interim/emb_cache .venv/bin/python scripts/export_demo_models.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 COLLISIONGUARD_EMB_CACHE_DIR=data/interim/emb_cache .venv/bin/streamlit run app.py
```

Tab 3 runs from the committed `outputs/` alone. Tab 2 also needs `data/splits/holdout_test.parquet` and `outputs/oof_predictions.parquet`, which steps 2 and 3 of *Reproducing the Results* write locally (both are gitignored). Tab 1 needs the bundle from `scripts/export_demo_models.py`. A tab whose inputs are missing shows how to create them, and the other tabs still load.

---

## Reproducing the Results

### Fast Verification (From Committed Outputs)

Re-render the publication figures and recompile the ACM SIGKDD report PDF. Three of the four figures render from committed outputs; the calibration figure also needs `outputs/oof_predictions.parquet` from step 3 below:

```bash
.venv/bin/python scripts/plot_results.py --outputs-dir outputs --figures-dir reports/figures
cd reports && tectonic final_report.tex
```

### Full End-to-End Pipeline (From Scratch)

Steps 1 and 2 require network access (Hugging Face Hub and GitHub), while Steps 3 through 5 run offline.

1. **Ingest `hao-li/AIDev` v5 and run 3-way `git merge-tree` replay:**
   ```bash
   .venv/bin/python scripts/ingest_aidev.py --local-raw-dir data/raw/aidev --output-dir data/interim
   .venv/bin/python scripts/run_merge_replay.py --input data/interim/candidate_pairs.parquet --checkpoint-path data/interim/replay_checkpoint.jsonl --output data/processed/labeled_pairs.parquet --snapshot-dir data/interim/repo_snapshots --skip-existing --workers 4
   ```

2. **Freeze 80/20 unseen-repository and chronological temporal splits:**
   ```bash
   .venv/bin/python scripts/create_splits.py --input data/processed/labeled_pairs.parquet --output-dir data/splits --holdout-frac 0.20 --seed 42
   .venv/bin/python -c "import pandas as pd; from collisionguard.eval.split import TemporalTrainTestSplit; df = pd.read_parquet('data/processed/labeled_pairs.parquet'); tr, te = TemporalTrainTestSplit(test_frac=0.20).split_data(df[df['is_valid'] == True].reset_index(drop=True)); tr.to_parquet('data/splits/temporal_train.parquet', index=False); te.to_parquet('data/splits/temporal_test.parquet', index=False)"
   ```

3. **Run 5-fold CV, locked holdout, and chronological temporal evaluations:**
   ```bash
   HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/run_pipeline.py --train-dev data/splits/train_dev.parquet --holdout data/splits/holdout_test.parquet --snapshots-dir data/interim/repo_snapshots --output-dir outputs --evaluate-holdout --seed 42
   HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/run_pipeline.py --train-dev data/splits/temporal_train.parquet --holdout data/splits/temporal_test.parquet --snapshots-dir data/interim/repo_snapshots --output-dir outputs/temporal --evaluate-holdout --seed 42
   ```

4. **Run leakage audit, ablations, SimPy queue sweep, and Same-to-Cross-Agent transfer:**
   ```bash
   HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/run_leakage_audit.py --input data/splits/train_dev.parquet --snapshots-dir data/interim/repo_snapshots --output-dir outputs --top-k 50 --seed 42
   HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/run_ablations.py --input data/splits/train_dev.parquet --snapshots-dir data/interim/repo_snapshots --output-dir outputs --n-splits 5 --seed 42
   .venv/bin/python scripts/run_simulation.py --eval-pairs outputs/oof_predictions.parquet --output outputs/sim_sweep.json --prob-col prob_cal --seed 42
   HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/run_transfer.py --train-pairs data/splits/train_dev.parquet --extra-pairs data/splits/holdout_test.parquet --snapshots-dir data/interim/repo_snapshots --output-dir outputs --n-splits 5 --n-bootstrap 1000 --seed 42
   ```

5. **Regenerate figures and export demo models:**
   ```bash
   .venv/bin/python scripts/plot_results.py --outputs-dir outputs --figures-dir reports/figures
   HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/export_demo_models.py --train-dev data/splits/train_dev.parquet --holdout data/splits/holdout_test.parquet --snapshots-dir data/interim/repo_snapshots
   ```

---

## Dataset Citation & Generative AI Disclosure

- **Dataset Citation:** Hao Li, Haoxiang Zhang, and Ahmed E. Hassan. 2026. *AIDev: Studying AI Coding Agents on GitHub (Dataset Release `hao-li/AIDev` v5; 361,296 AIDev-pop PRs across 25,403 repositories).* Proceedings of the 23rd IEEE/ACM International Conference on Mining Software Repositories (MSR '26), `arXiv:2602.09185`.
- **Generative AI Disclosure:** In compliance with course academic integrity policy, the authors used Claude (Anthropic) and Gemini (Google) as assistive tools for refactoring boilerplate, test scaffolding, and LaTeX formatting. All experimental pipelines, feature engineering, model runs, and numeric results in `outputs/*.json` and `reports/figures/*.pdf` were independently executed and verified by the authors.
