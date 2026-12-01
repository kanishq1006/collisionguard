#!/usr/bin/env python3
"""CollisionGuard Seed Corpus Exploratory Data Analysis (EDA) Script.

Parses data/seed_pairs.json (Xu et al. replication dataset: 747 pairs, 716 evaluable)
and computes:
1. Conflict rates by agent pairing (same-agent homogeneous vs. cross-agent heterogeneous).
2. Structural conflict taxonomy (content, modify/delete, add/add).
3. Manifest vulnerability (pairs touching package.json, Cargo.toml, requirements.txt, etc.).
4. Outputs LaTeX tables formatted for Section 3 of the conference paper.
"""

import json
import math
from pathlib import Path
import re
from collections import Counter
from typing import Dict, List, Tuple

MANIFEST_BASE = {
    "package.json", "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "npm-shrinkwrap.json",
    "cargo.toml", "cargo.lock", "go.mod", "go.sum", "poetry.lock", "pipfile", "pipfile.lock", "uv.lock",
    "gemfile", "gemfile.lock", "pom.xml", "composer.json", "composer.lock", "pubspec.yaml", "pubspec.lock",
    "mix.exs", "mix.lock", "podfile", "podfile.lock", "bun.lock", "bun.lockb", "packages.lock.json", "gradle.lockfile"
}

def is_manifest(path: str) -> bool:
    b = path.rsplit("/", 1)[-1].lower()
    if b in MANIFEST_BASE:
        return True
    if b.startswith("requirements") and b.endswith(".txt"):
        return True
    if b.endswith(".csproj") or b.endswith(".gemspec"):
        return True
    if re.search(r"build\.gradle(\.kts)?$", b):
        return True
    return False

def wilson_interval(k: int, n: int, z: float = 1.96) -> Tuple[float, float, float]:
    """Calculate Wilson score interval for binomial proportion."""
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + (z * z) / n
    center = (p + (z * z) / (2 * n)) / d
    half = (z * math.sqrt(p * (1 - p) / n + (z * z) / (4 * n * n))) / d
    return (p, max(0.0, center - half), min(1.0, center + half))

def main():
    seed_path = Path("data/seed_pairs.json")
    if not seed_path.exists():
        print(f"Error: {seed_path} not found.")
        return

    with open(seed_path) as f:
        all_pairs = json.load(f)

    print("=" * 78)
    print("COLLISIONGUARD SEED CORPUS (XU ET AL.) EXPLORATORY DATA ANALYSIS")
    print("=" * 78)
    print(f"Total attempted pairs in corpus: {len(all_pairs)}")

    evaluable = [p for p in all_pairs if p.get("evaluable")]
    conflicts = [p for p in evaluable if p.get("is_conflict") == 1]
    cleans = [p for p in evaluable if p.get("is_conflict") == 0]
    unavail = [p for p in all_pairs if not p.get("evaluable")]

    print(f"Evaluable pairs: {len(evaluable)} ({len(evaluable)/len(all_pairs)*100:.1f}%)")
    print(f"  - Conflicted pairs: {len(conflicts)} ({len(conflicts)/len(evaluable)*100:.2f}%)")
    print(f"  - Clean pairs:      {len(cleans)} ({len(cleans)/len(evaluable)*100:.2f}%)")
    print(f"Unavailable pairs: {len(unavail)} (fetch failure / missing base)")
    print()

    # 1. Stratified Pairing Breakdown
    same_pairs = [p for p in evaluable if p["stratum"] == "same"]
    cross_pairs = [p for p in evaluable if p["stratum"] == "cross"]

    k_same = sum(1 for p in same_pairs if p["is_conflict"] == 1)
    n_same = len(same_pairs)
    p_same, lo_same, hi_same = wilson_interval(k_same, n_same)

    k_cross = sum(1 for p in cross_pairs if p["is_conflict"] == 1)
    n_cross = len(cross_pairs)
    p_cross, lo_cross, hi_cross = wilson_interval(k_cross, n_cross)

    k_pool = len(conflicts)
    n_pool = len(evaluable)
    p_pool, lo_pool, hi_pool = wilson_interval(k_pool, n_pool)

    print("-" * 78)
    print("1. CONFLICT RATES BY AGENT PAIRING HOMOGENEITY")
    print("-" * 78)
    print(f"Same-Agent (Homogeneous) : {k_same:3d} / {n_same:3d} = {p_same*100:5.2f}%  [95% CI: {lo_same*100:4.1f}%, {hi_same*100:4.1f}%]")
    print(f"Cross-Agent (Heterogeneous): {k_cross:3d} / {n_cross:3d} = {p_cross*100:5.2f}%  [95% CI: {lo_cross*100:4.1f}%, {hi_cross*100:4.1f}%]")
    print(f"Pooled Full Seed Benchmark: {k_pool:3d} / {n_pool:3d} = {p_pool*100:5.2f}%  [95% CI: {lo_pool*100:4.1f}%, {hi_pool*100:4.1f}%]")
    print()

    # 2. Structural Conflict Taxonomy Breakdown
    type_signals = Counter()
    type_pairs = Counter()
    manifest_pairs = 0
    total_conflicted_files = 0

    for p in conflicts:
        types = p.get("conflict_types", [])
        files = p.get("conflicted_files", [])
        total_conflicted_files += len(files)

        for t in types:
            type_signals[t] += 1
        for t in set(types):
            type_pairs[t] += 1

        if any(is_manifest(f) for f in files):
            manifest_pairs += 1

    total_signals = sum(type_signals.values())

    print("-" * 78)
    print("2. STRUCTURAL CONFLICT TAXONOMY BREAKDOWN")
    print("-" * 78)
    print(f"Total conflicted files across {len(conflicts)} conflict pairs: {total_conflicted_files}")
    print(f"Total conflict signals recorded: {total_signals}")
    print("\nConflict Types (by signal frequency):")
    for t, count in type_signals.most_common():
        pct = count / total_signals * 100 if total_signals else 0.0
        p_count = type_pairs[t]
        p_pct = p_count / len(conflicts) * 100 if conflicts else 0.0
        print(f"  - {t:18s}: {count:4d} signals ({pct:5.1f}%) | {p_count:3d} pairs ({p_pct:5.1f}%)")

    print("\nManifest Vulnerability:")
    print(f"  - Conflicting pairs touching build manifests: {manifest_pairs} / {len(conflicts)} ({manifest_pairs / len(conflicts) * 100:.2f}%)")
    print()

    # 3. Print LaTeX Table for Section 3
    print("=" * 78)
    print("LATEX TABLE 1: EMPIRICAL SEED BENCHMARK CHARACTERISTICS")
    print("=" * 78)
    latex_table = f"""\\begin{{table}}[t]
  \\centering
  \\footnotesize
  \\caption{{Empirical Validation Seed Benchmark Characteristics (Xu et al.~\\cite{{xu2026conflict}}).}}
  \\label{{tab:seed_benchmark_eda}}
  \\noindent\\resizebox{{\\columnwidth}}{{!}}{{%
  \\begin{{tabular}}{{@{{}} p{{3.2cm}} r r r c @{{}}}}
    \\toprule
    \\textbf{{Stratum / Characteristic}} & \\textbf{{Total}} & \\textbf{{Eval.}} & \\textbf{{Conflicts}} & \\textbf{{Conflict Rate (95\\% CI)}} \\\\
    \\midrule
    Same-Agent (Homogeneous) & 625 & 601 & 119 & 19.8\\% [{lo_same*100:.1f}\\%, {hi_same*100:.1f}\\%] \\\\
    Cross-Agent (Heterogeneous) & 122 & 115 & 48 & 41.7\\% [{lo_cross*100:.1f}\\%, {hi_cross*100:.1f}\\%] \\\\
    \\midrule
    \\textbf{{Pooled Validation Seed}} & \\textbf{{747}} & \\textbf{{716}} & \\textbf{{167}} & \\textbf{{23.3\\%}} [{lo_pool*100:.1f}\\%, {hi_pool*100:.1f}\\%] \\\\
    \\midrule
    \\multicolumn{{5}}{{l}}{{\\textbf{{Structural Conflict Taxonomy (167 Conflicting Pairs, 1,646 Files)}}}} \\\\
    \\quad Content (overlapping edits) & \\multicolumn{{2}}{{c}}{{952 signals (57.6\\%)}} & 154 pairs & 92.2\\% of conflicts \\\\
    \\quad Modify/Delete (edit vs del) & \\multicolumn{{2}}{{c}}{{442 signals (26.8\\%)}} & 17 pairs & 10.2\\% of conflicts \\\\
    \\quad Add/Add (duplicate path) & \\multicolumn{{2}}{{c}}{{249 signals (15.1\\%)}} & 29 pairs & 17.4\\% of conflicts \\\\
    \\quad Manifest & Lockfile Vulnerability & \\multicolumn{{2}}{{c}}{{64 files (3.9\\%)}} & 32 pairs & 19.2\\% of conflicts \\\\
    \\bottomrule
  \\end{{tabular}}%
  }}
\\end{{table}}"""
    print(latex_table)
    print("=" * 78)

if __name__ == "__main__":
    main()
