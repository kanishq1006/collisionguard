#!/usr/bin/env python3
"""Create 20% unseen-repository holdout and chronological split manifests for CollisionGuard.

Writes:
  - data/splits/train_dev.parquet
  - data/splits/holdout_test.parquet
  - data/splits/split_manifest.json
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from collisionguard.eval.split import TemporalTrainTestSplit, _extract_pair_label, create_repo_holdout_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _summary_stats(df: pd.DataFrame) -> Dict[str, Any]:
    conflicts = sum(_extract_pair_label(r) for r in df.to_dict("records"))
    total = int(len(df))
    repos = int(df["repo_url"].nunique()) if "repo_url" in df.columns else 0
    return {
        "n_pairs": total,
        "n_repos": repos,
        "n_conflicts": conflicts,
        "conflict_rate": round(conflicts / total, 4) if total > 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 20% unseen-repo holdout & temporal split manifest.")
    parser.add_argument("--input", type=str, default="data/processed/labeled_pairs.parquet", help="Labeled pairs parquet")
    parser.add_argument("--output-dir", type=str, default="data/splits", help="Output splits directory")
    parser.add_argument("--holdout-frac", type=float, default=0.20, help="Fraction of repositories in holdout_test")
    parser.add_argument("--seed", type=int, default=42, help="Random state seed")
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Labeled input file not found: {in_path}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(in_path)
    if "is_valid" in df.columns:
        df = df[df["is_valid"] == True].reset_index(drop=True)  # noqa: E712
    if "evaluable" in df.columns:
        df = df[df["evaluable"] == True].reset_index(drop=True)  # noqa: E712

    train_dev_df, holdout_df = create_repo_holdout_split(
        df,
        holdout_frac=args.holdout_frac,
        random_state=args.seed,
    )

    train_repos = set(train_dev_df["repo_url"].astype(str))
    holdout_repos = set(holdout_df["repo_url"].astype(str))
    assert len(train_repos & holdout_repos) == 0, "Zero repository overlap invariant failed!"

    train_out = out_dir / "train_dev.parquet"
    holdout_out = out_dir / "holdout_test.parquet"
    train_dev_df.to_parquet(train_out, index=False)
    holdout_df.to_parquet(holdout_out, index=False)

    manifest: Dict[str, Any] = {
        "source_file": str(in_path),
        "holdout_frac": args.holdout_frac,
        "random_state": args.seed,
        "repo_overlap_count": 0,
        "train_dev": _summary_stats(train_dev_df),
        "holdout_test": _summary_stats(holdout_df),
    }

    # Add temporal split statistics when dispatch timestamps exist
    has_ts = any(
        c in df.columns and df[c].notna().all()
        for c in ("issue_created_at_b", "issue_created_at_a", "pr_created_at_b", "pr_created_at_a")
    )
    if has_ts and len(df) >= 2:
        try:
            temp_splitter = TemporalTrainTestSplit(test_frac=args.holdout_frac)
            temp_train, temp_test = temp_splitter.split_data(df)
            manifest["temporal_split"] = {
                "train": _summary_stats(temp_train),
                "test": _summary_stats(temp_test),
            }
        except Exception as exc:
            logger.warning("Skipping temporal split stats: %s", exc)

    manifest_out = out_dir / "split_manifest.json"
    with open(manifest_out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info("Saved splits and manifest to %s", out_dir)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
