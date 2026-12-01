from dataclasses import dataclass, field
import logging
from pathlib import Path
import re
import subprocess
from typing import List, Optional

from collisionguard.conflict.overlap import is_manifest_file
from collisionguard.eval.taxonomy import parse_merge_tree_conflicts

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MergeReplayResult:
    """Represents the outcome of a headless 3-way Git merge replay."""

    label: int
    conflict_files: List[str] = field(default_factory=list)
    base_commit: Optional[str] = None
    is_valid: bool = True
    error_message: Optional[str] = None
    conflict_types: List[str] = field(default_factory=list)
    conflicting_files: List[str] = field(default_factory=list)
    has_manifest_conflict: bool = False
    drop_reason: Optional[str] = None

    def __post_init__(self) -> None:
        files = list(self.conflict_files) if self.conflict_files else list(self.conflicting_files)
        object.__setattr__(self, "conflict_files", files)
        object.__setattr__(self, "conflicting_files", list(files))
        if not self.has_manifest_conflict and files:
            object.__setattr__(self, "has_manifest_conflict", any(is_manifest_file(f) for f in files))


def _clean_conflict_path(path: str) -> str:
    """Normalize conflict file path and strip merge status artifacts."""
    if not path:
        return ""
    clean = str(path).replace("\\", "/").strip()
    if "\t" in clean:
        clean = clean.split("\t")[-1].strip()
    if "CONFLICT" in clean and " in " in clean:
        clean = clean.split(" in ")[-1].strip()
    if clean.startswith("Auto-merging "):
        clean = clean.replace("Auto-merging ", "").strip()
    return clean.lstrip("/")


def find_merge_base(repo_dir: str | Path, commit_a: str, commit_b: str) -> Optional[str]:
    """Identify lowest common ancestor commit for two Git revisions."""
    cmd = ["git", "-C", str(repo_dir), "merge-base", commit_a, commit_b]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            base = proc.stdout.strip()
            return base if base else None
        return None
    except Exception as exc:
        logger.error("Failed to resolve merge-base between %s and %s: %s", commit_a, commit_b, exc)
        return None


_STAGE_LINE_RE = re.compile(r"^\d+\s+[0-9a-fA-F]{40,64}\s+[123]\t(.+)$")


def _extract_stage_paths(stdout: str) -> List[str]:
    """Extract conflicted file paths from the stage info section of git merge-tree output."""
    paths: List[str] = []
    for line in stdout.splitlines():
        if not line.strip():
            # Stage info block precedes the first blank line before messages
            if paths:
                break
            continue
        m = _STAGE_LINE_RE.match(line)
        if m:
            cleaned = _clean_conflict_path(m.group(1))
            if cleaned:
                paths.append(cleaned)
    return paths


def _object_exists(repo_dir: str | Path, rev: str) -> bool:
    """Return True if revision exists in git object database."""
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "cat-file", "-e", f"{rev}^{{commit}}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    return proc.returncode == 0


def evaluate_merge_tree(repo_dir: str | Path, commit_a: str, commit_b: str) -> MergeReplayResult:
    """Evaluate 3-way merge conflict headlessly using git merge-tree.

    Contract:
    - Exit code 0: Clean merge (label = 0), no conflicting files.
    - Exit code 1: Merge conflict detected (label = 1), parsed via parse_merge_tree_conflicts().
    - Exit code > 1: Repository corruption, missing refs, or syntax error (is_valid = False).
    """
    base = find_merge_base(repo_dir, commit_a, commit_b)
    if not base:
        has_a = _object_exists(repo_dir, commit_a)
        has_b = _object_exists(repo_dir, commit_b)
        reason = "missing_refs" if (not has_a or not has_b) else "missing_merge_base"
        return MergeReplayResult(
            label=-1,
            is_valid=False,
            error_message=f"Missing common ancestor commit between {commit_a} and {commit_b}",
            drop_reason=reason,
        )

    # Modern Git (2.38+) 3-way syntax preserving CONFLICT (...) messages
    modern_cmd = [
        "git",
        "-C",
        str(repo_dir),
        "merge-tree",
        "--write-tree",
        "--messages",
        commit_a,
        commit_b,
    ]

    try:
        import os

        git_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        proc = subprocess.run(
            modern_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=90,
            env=git_env,
            check=False,
        )

        # If modern syntax is supported
        if proc.returncode in (0, 1) and "usage:" not in proc.stderr:
            if proc.returncode == 0:
                return MergeReplayResult(
                    label=0,
                    conflict_files=[],
                    base_commit=base,
                    is_valid=True,
                )

            parsed = parse_merge_tree_conflicts(proc.stdout)
            parsed_files = [_clean_conflict_path(path) for _, path in parsed if _clean_conflict_path(path)]
            stage_files = _extract_stage_paths(proc.stdout)
            cleaned = sorted(list(set(parsed_files) | set(stage_files)))
            conflict_types = [cat.value for cat, _ in parsed]
            has_manifest = any(is_manifest_file(f) for f in cleaned)

            return MergeReplayResult(
                label=1,
                conflict_files=cleaned,
                base_commit=base,
                is_valid=True,
                conflict_types=conflict_types,
                conflicting_files=cleaned,
                has_manifest_conflict=has_manifest,
            )

        is_unsupported_modern = (
            "usage:" in proc.stderr.lower()
            or "unknown option" in proc.stderr.lower()
            or proc.returncode == 129
        )
        if not is_unsupported_modern:
            return MergeReplayResult(
                label=-1,
                is_valid=False,
                base_commit=base,
                error_message=proc.stderr.strip() or f"git merge-tree failed with code {proc.returncode}",
                drop_reason="merge_tree_error",
            )

        # Legacy Git (<= 2.37) syntax fallback: git merge-tree <base-tree> <branch1> <branch2>
        legacy_cmd = ["git", "-C", str(repo_dir), "merge-tree", base, commit_a, commit_b]
        legacy_proc = subprocess.run(
            legacy_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=90,
            env=git_env,
            check=False,
        )

        if legacy_proc.returncode != 0:
            return MergeReplayResult(
                label=-1,
                is_valid=False,
                base_commit=base,
                error_message=legacy_proc.stderr.strip() or f"git merge-tree failed with code {legacy_proc.returncode}",
                drop_reason="merge_tree_error",
            )

        stdout = legacy_proc.stdout
        has_conflict = (
            "+<<<<<<<" in stdout
            or "changed in both" in stdout
            or "added in both" in stdout
            or "deleted in " in stdout
        )
        if not has_conflict:
            return MergeReplayResult(
                label=0,
                conflict_files=[],
                base_commit=base,
                is_valid=True,
            )

        parsed = parse_merge_tree_conflicts(stdout)
        conflict_files = [_clean_conflict_path(path) for _, path in parsed if _clean_conflict_path(path)]
        conflict_types = [cat.value for cat, _ in parsed]

        # Fallback scan if conflict markers appeared without standard block headers
        if not conflict_files:
            lines = stdout.splitlines()
            for idx, line in enumerate(lines):
                if any(marker in line for marker in ("changed in both", "added in both", "deleted in ")):
                    for sub_line in lines[idx + 1 : idx + 6]:
                        parts = sub_line.strip().split(None, 3)
                        if len(parts) >= 4 and parts[0] in ("our", "their", "base", "result"):
                            cpath = _clean_conflict_path(parts[3])
                            if cpath:
                                conflict_files.append(cpath)
                            break

        cleaned = sorted(list(set(conflict_files)))
        has_manifest = any(is_manifest_file(f) for f in cleaned)
        return MergeReplayResult(
            label=1,
            conflict_files=cleaned,
            base_commit=base,
            is_valid=True,
            conflict_types=conflict_types,
            conflicting_files=cleaned,
            has_manifest_conflict=has_manifest,
        )

    except subprocess.TimeoutExpired:
        return MergeReplayResult(
            label=-1,
            is_valid=False,
            base_commit=base,
            error_message="git merge-tree timed out",
            drop_reason="merge_tree_timeout",
        )
    except Exception as exc:
        return MergeReplayResult(
            label=-1,
            is_valid=False,
            base_commit=base,
            error_message=str(exc),
            drop_reason="merge_tree_exception",
        )

