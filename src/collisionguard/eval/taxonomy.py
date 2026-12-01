from enum import Enum
import logging
import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from collisionguard.data.dataset import ConcurrentTaskPair, TaskRecord

logger = logging.getLogger(__name__)


class ConflictCategory(str, Enum):
    """Structural categories of Git merge conflicts."""

    CONTENT = "content"
    MODIFY_DELETE = "modify_delete"
    ADD_ADD = "add_add"
    RENAME_OTHER = "rename_other"
    CLEAN = "clean"


_CONFLICT_HEADER_RE = re.compile(r"^CONFLICT\s*\(([^)]+)\):\s*(.+)$")


def _extract_path_from_conflict_message(conflict_type: str, message: str) -> str:
    """Extract the primary file path from a Git merge-tree CONFLICT message."""
    ctype = conflict_type.strip().lower()
    msg = message.strip()

    # "Merge conflict in <path>" (content, add/add, etc.)
    match_in = re.search(r"Merge conflict in\s+(.+?)\s*$", msg)
    if match_in:
        return match_in.group(1).strip().strip("\"'")

    # "Rename <old>-><new> in ..." (rename/rename)
    match_rename_arrow = re.match(r"Rename\s+(.+?)->.+?\s+in\s+", msg)
    if match_rename_arrow:
        return match_rename_arrow.group(1).strip().strip("\"'")

    # "<old> renamed to <new> in ..." (rename/delete, rename/rename)
    match_renamed_to = re.match(r"(.+?)\s+renamed to\s+", msg)
    if match_renamed_to:
        return match_renamed_to.group(1).strip().strip("\"'")

    # "<path> deleted in ..." (modify/delete, rename/delete)
    match_deleted = re.match(r"(.+?)\s+deleted in\s+", msg)
    if match_deleted:
        return match_deleted.group(1).strip().strip("\"'")

    # "<path> added in ..." (file location)
    match_added = re.match(r"(.+?)\s+added in\s+", msg)
    if match_added:
        return match_added.group(1).strip().strip("\"'")

    # "... in <path>" fallback (e.g. directory/file, distinct types)
    match_tail_in = re.search(r"\bin\s+([^\s]+)\s*$", msg)
    if match_tail_in and ctype not in ("modify/delete", "rename/delete"):
        return match_tail_in.group(1).strip().strip("\"'")

    # Final fallback: first whitespace-delimited token
    parts = msg.split()
    return parts[0].strip().strip("\"'") if parts else ""


def _map_conflict_header_type(conflict_type: str) -> ConflictCategory:
    """Map raw Git CONFLICT (<type>) label into ConflictCategory."""
    ctype = conflict_type.strip().lower()
    if ctype == "content":
        return ConflictCategory.CONTENT
    if ctype == "modify/delete":
        return ConflictCategory.MODIFY_DELETE
    if ctype == "add/add":
        return ConflictCategory.ADD_ADD
    return ConflictCategory.RENAME_OTHER


def _extract_legacy_stage_path(lines: List[str], start_idx: int) -> str:
    """Extract file path from indented stage lines following a legacy merge-tree header."""
    for next_line in lines[start_idx + 1 : start_idx + 6]:
        stripped = next_line.strip()
        if not stripped:
            break
        parts = stripped.split(None, 3)
        if len(parts) >= 4 and parts[0] in ("our", "their", "base", "result"):
            return parts[3].strip()
    return ""


def parse_merge_tree_conflicts(stdout: str) -> List[Tuple[ConflictCategory, str]]:
    """Parse git merge-tree stdout into structural conflict categories and file paths.

    Handles both Git 2.38+ `--messages` output:
    - CONFLICT (content): Merge conflict in <file>
    - CONFLICT (modify/delete): <file> deleted in ... and modified in ...
    - CONFLICT (add/add): Merge conflict in <file>
    - CONFLICT (rename/rename | rename/delete | rename/add | file location | distinct types | directory/file): ...
    And legacy 3-way text outputs:
    - 'changed in both', 'added in both', 'deleted in our/their'
    """
    if not stdout:
        return []

    results: List[Tuple[ConflictCategory, str]] = []
    lines = stdout.splitlines()

    for idx, line in enumerate(lines):
        line_clean = line.strip()
        if not line_clean:
            continue

        # Modern Git 2.38+ CONFLICT (<type>): <message>
        header_match = _CONFLICT_HEADER_RE.match(line_clean)
        if header_match:
            raw_type, msg = header_match.group(1), header_match.group(2)
            category = _map_conflict_header_type(raw_type)
            file_path = _extract_path_from_conflict_message(raw_type, msg)
            if file_path:
                results.append((category, file_path))
            continue

        # Legacy single-line or block modify/delete
        if "deleted in" in line_clean and ("modified in" in line_clean or "changed" in line_clean):
            parts = line_clean.split()
            path = parts[-1] if parts else ""
            if path:
                results.append((ConflictCategory.MODIFY_DELETE, path))
            continue

        if line_clean.startswith("deleted in"):
            path = _extract_legacy_stage_path(lines, idx)
            if path:
                results.append((ConflictCategory.MODIFY_DELETE, path))
            continue

        # Legacy add/add block
        if "added in both" in line_clean:
            path = _extract_legacy_stage_path(lines, idx)
            if path:
                results.append((ConflictCategory.ADD_ADD, path))
            continue

        # Legacy content block
        if "changed in both" in line_clean:
            path = _extract_legacy_stage_path(lines, idx)
            if path:
                results.append((ConflictCategory.CONTENT, path))
            continue

    return results


def classify_pair_conflict(
    pair: Union[ConcurrentTaskPair, Any],
    merge_stdout: Optional[str] = None,
) -> ConflictCategory:
    """Classify a concurrent task pair into a primary structural conflict category."""
    # If merge-tree stdout is provided, extract directly
    if merge_stdout:
        parsed = parse_merge_tree_conflicts(merge_stdout)
        if parsed:
            categories = [cat for cat, _ in parsed]
            if ConflictCategory.MODIFY_DELETE in categories:
                return ConflictCategory.MODIFY_DELETE
            if ConflictCategory.ADD_ADD in categories:
                return ConflictCategory.ADD_ADD
            if ConflictCategory.RENAME_OTHER in categories:
                return ConflictCategory.RENAME_OTHER
            if ConflictCategory.CONTENT in categories:
                return ConflictCategory.CONTENT

    # Check pair label
    is_conflict = (
        pair.label == 1
        if hasattr(pair, "label") and pair.label is not None
        else getattr(pair, "is_conflict", False)
    )
    if not is_conflict:
        return ConflictCategory.CLEAN

    # Fallback heuristic: file modifications
    task_a = getattr(pair, "task_a", None)
    task_b = getattr(pair, "task_b", None)
    if task_a and task_b:
        files_a = set(getattr(task_a, "modified_files", []))
        files_b = set(getattr(task_b, "modified_files", []))
        if files_a & files_b:
            return ConflictCategory.CONTENT

    return ConflictCategory.CONTENT


def compute_taxonomy_metrics(
    y_true_categories: List[Union[ConflictCategory, str]],
    y_prob: Union[np.ndarray, List[float]],
    threshold: float = 0.5,
) -> Dict[str, Dict[str, float]]:
    """Compute precision, recall, F1, and PR-AUC breakdown across structural conflict types.

    Args:
        y_true_categories: List of ground-truth ConflictCategory strings or enum members.
        y_prob: Model predicted probabilities of conflict P(Conflict).
        threshold: Decision threshold for computing precision and recall.

    Returns:
        Dictionary mapping conflict category names to performance metrics.
    """
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_pred = (y_p >= threshold).astype(int)

    cat_strs = [
        c.value if isinstance(c, ConflictCategory) else str(c).lower()
        for c in y_true_categories
    ]

    target_categories = [
        ConflictCategory.CONTENT.value,
        ConflictCategory.MODIFY_DELETE.value,
        ConflictCategory.ADD_ADD.value,
        ConflictCategory.RENAME_OTHER.value,
    ]

    breakdown: Dict[str, Dict[str, float]] = {}

    for cat in target_categories:
        binary_true = np.array([1 if c == cat else 0 for c in cat_strs], dtype=int)
        support = int(np.sum(binary_true))

        if support == 0:
            breakdown[cat] = {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "pr_auc": 0.0,
                "support": 0,
            }
            continue

        # Precision, recall, and F1 at threshold
        p, r, f1, _ = precision_recall_fscore_support(
            binary_true, y_pred, average="binary", zero_division=0.0
        )

        # PR-AUC for this category
        if len(np.unique(binary_true)) > 1:
            pr_auc = float(average_precision_score(binary_true, y_p))
        else:
            pr_auc = float(p)

        breakdown[cat] = {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f1), 4),
            "pr_auc": round(float(pr_auc), 4),
            "support": support,
        }

    return breakdown
