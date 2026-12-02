from abc import ABC, abstractmethod
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import lightgbm as lgb
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from collisionguard.conflict.model import ConflictRiskClassifier
from collisionguard.conflict.overlap import (
    STAGE2_FEATURE_COLUMNS,
    compute_pairwise_overlap_features,
    is_manifest_file,
)
from collisionguard.data.dataset import ConcurrentTaskPair, TaskRecord
from collisionguard.localization.retrieval import load_sentence_transformer, tokenize_path_and_text

logger = logging.getLogger(__name__)

_SHARED_BASELINE_ENCODERS: Dict[str, Any] = {}
_SHARED_BASELINE_BM25: Dict[Tuple[str, int, str, str], Tuple[Any, List[str]]] = {}


def _get_shared_encoder(model_name: str) -> Any:
    if model_name not in _SHARED_BASELINE_ENCODERS:
        _SHARED_BASELINE_ENCODERS[model_name] = load_sentence_transformer(model_name)
    return _SHARED_BASELINE_ENCODERS[model_name]


def _get_pair_label(p: Any) -> int:
    """Extract binary conflict label supporting both label and is_conflict fields."""
    if hasattr(p, "label") and p.label is not None:
        return int(p.label)
    if hasattr(p, "is_conflict"):
        return 1 if p.is_conflict else 0
    return 0


def _get_pair_overlap_hours(p: Any) -> float:
    """Extract overlap duration supporting both field naming variations."""
    return float(getattr(p, "overlap_duration_hours", getattr(p, "duration_overlap_hours", 0.0)))


class BaseConflictBaseline(ABC):
    """Abstract interface for merge conflict baselines."""

    @abstractmethod
    def fit(self, pairs: List[ConcurrentTaskPair], y: Optional[np.ndarray] = None) -> "BaseConflictBaseline":
        pass

    @abstractmethod
    def predict_proba(self, pairs: List[ConcurrentTaskPair]) -> np.ndarray:
        pass

    def predict(self, pairs: List[ConcurrentTaskPair], threshold: float = 0.5) -> np.ndarray:
        probs = self.predict_proba(pairs)
        return (probs >= threshold).astype(int)


class BaseRateBaseline(BaseConflictBaseline):
    """Predicts a constant probability matching the empirical training incidence."""

    def __init__(self, base_rate: float = 0.23):
        self.base_rate = float(base_rate)

    def fit(self, pairs: List[ConcurrentTaskPair], y: Optional[np.ndarray] = None) -> "BaseRateBaseline":
        if y is not None and len(y) > 0:
            self.base_rate = float(np.mean(y))
        elif pairs:
            labels = [_get_pair_label(p) for p in pairs]
            self.base_rate = float(np.mean(labels))
        return self

    def predict_proba(self, pairs: List[ConcurrentTaskPair]) -> np.ndarray:
        n = len(pairs)
        return np.full(n, self.base_rate, dtype=float)


class TextSimilarityBaseline(BaseConflictBaseline):
    """Logistic regression baseline trained solely on semantic cosine similarity of issue texts."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._embedder = None
        self.clf = LogisticRegression(random_state=42)
        self.is_fitted = False

    def _get_embedder(self):
        if self._embedder is None:
            self._embedder = _get_shared_encoder(self.model_name)
        return self._embedder

    def _compute_cosine_similarities(self, pairs: List[ConcurrentTaskPair]) -> np.ndarray:
        if not pairs:
            return np.empty((0, 1), dtype=float)

        embedder = self._get_embedder()
        # Collect unique issue texts and batch-encode once
        text_cache: Dict[str, np.ndarray] = {}
        missing_tasks: List[TaskRecord] = []
        seen_ids: Set[str] = set()
        for p in pairs:
            for task in (p.task_a, p.task_b):
                if task.task_id not in seen_ids:
                    seen_ids.add(task.task_id)
                    missing_tasks.append(task)
        if missing_tasks:
            texts = [f"{t.issue_title} {t.issue_body}".strip() for t in missing_tasks]
            embs = embedder.encode(
                texts,
                batch_size=256,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            for t, emb in zip(missing_tasks, embs):
                text_cache[t.task_id] = emb

        sims = []
        for p in pairs:
            vec_a = text_cache[p.task_a.task_id]
            vec_b = text_cache[p.task_b.task_id]
            sim = float(np.dot(vec_a, vec_b))
            sims.append(sim)

        return np.array(sims, dtype=float).reshape(-1, 1)

    def fit(self, pairs: List[ConcurrentTaskPair], y: Optional[np.ndarray] = None) -> "TextSimilarityBaseline":
        X = self._compute_cosine_similarities(pairs)
        if y is None:
            y = np.array([_get_pair_label(p) for p in pairs])

        if len(np.unique(y)) > 1:
            self.clf.fit(X, y)
        else:
            # Fallback if single class
            self.clf.classes_ = np.array([0, 1])
            self.clf.intercept_ = np.array([0.0])
            self.clf.coef_ = np.array([[1.0]])

        self.is_fitted = True
        return self

    def predict_proba(self, pairs: List[ConcurrentTaskPair]) -> np.ndarray:
        if not pairs:
            return np.empty(0, dtype=float)
        X = self._compute_cosine_similarities(pairs)
        if not self.is_fitted:
            # Simple sigmoid scaling of cosine similarity if unfitted
            return 1.0 / (1.0 + np.exp(-3.0 * X.flatten()))
        return self.clf.predict_proba(X)[:, 1]


class BM25OverlapBaseline(BaseConflictBaseline):
    """Raw lexical BM25 candidate overlap heuristic without learned footprint ranker."""

    def __init__(self, top_k: int = 50, repo_file_trees: Optional[Dict[str, List[str]]] = None):
        self.top_k = top_k
        self.repo_file_trees = repo_file_trees or {}
        self.clf = LogisticRegression(random_state=42)
        self.is_fitted = False

    def _extract_bm25_candidates(self, task: TaskRecord) -> Set[str]:
        repo_files = self.repo_file_trees.get(task.repo_url, [])
        if not repo_files:
            return set()
        bm25_key = (task.repo_url, len(repo_files), repo_files[0], repo_files[-1])
        cached = _SHARED_BASELINE_BM25.get(bm25_key)
        if cached is None:
            corpus_tokens = [tokenize_path_and_text(p) for p in repo_files]
            if not any(corpus_tokens):
                return set()
            from rank_bm25 import BM25Okapi

            bm25 = BM25Okapi(corpus_tokens)
            if len(_SHARED_BASELINE_BM25) < 512:
                _SHARED_BASELINE_BM25[bm25_key] = (bm25, repo_files)
        else:
            bm25, repo_files = cached
        query_text = f"{task.issue_title} {task.issue_body}".strip()
        query_tokens = tokenize_path_and_text(query_text)
        if not query_tokens:
            return set()
        scores = bm25.get_scores(query_tokens)
        k = min(self.top_k, len(repo_files))
        ranked_idx = np.argsort(scores)[::-1][:k]
        return {repo_files[i] for i in ranked_idx if scores[i] > 0}

    def _compute_overlap_features(self, pairs: List[ConcurrentTaskPair]) -> np.ndarray:
        if not pairs:
            return np.empty((0, 1), dtype=float)

        task_candidates: Dict[str, Set[str]] = {}
        for p in pairs:
            for task in (p.task_a, p.task_b):
                if task.task_id not in task_candidates:
                    task_candidates[task.task_id] = self._extract_bm25_candidates(task)

        jaccards = []
        for p in pairs:
            cand_a = task_candidates[p.task_a.task_id]
            cand_b = task_candidates[p.task_b.task_id]
            union = cand_a | cand_b
            inter = cand_a & cand_b
            jaccard = float(len(inter)) / float(len(union)) if union else 0.0
            jaccards.append(jaccard)

        return np.array(jaccards, dtype=float).reshape(-1, 1)

    def fit(self, pairs: List[ConcurrentTaskPair], y: Optional[np.ndarray] = None) -> "BM25OverlapBaseline":
        X = self._compute_overlap_features(pairs)
        if y is None:
            y = np.array([_get_pair_label(p) for p in pairs])

        if len(np.unique(y)) > 1:
            self.clf.fit(X, y)
        else:
            self.clf.classes_ = np.array([0, 1])
            self.clf.intercept_ = np.array([0.0])
            self.clf.coef_ = np.array([[2.0]])

        self.is_fitted = True
        return self

    def predict_proba(self, pairs: List[ConcurrentTaskPair]) -> np.ndarray:
        if not pairs:
            return np.empty(0, dtype=float)
        X = self._compute_overlap_features(pairs)
        if not self.is_fitted:
            # Fallback linear clipping
            return np.clip(X.flatten(), 0.0, 1.0)
        return self.clf.predict_proba(X)[:, 1]


class TrueFileFootprintOracle(BaseConflictBaseline):
    """Theoretical upper bound: Stage 2 LightGBM evaluated with ground-truth modified files."""

    def __init__(self, n_estimators: int = 100, random_state: int = 42):
        self.classifier = ConflictRiskClassifier(n_estimators=n_estimators, random_state=random_state)
        self.is_fitted = False

    def _extract_oracle_features(self, pairs: List[ConcurrentTaskPair]) -> np.ndarray:
        feature_rows = []
        for p in pairs:
            # Perfect Stage 1 probability footprint: 1.0 for true modified files
            probs_a = {f: 1.0 for f in p.task_a.modified_files}
            probs_b = {f: 1.0 for f in p.task_b.modified_files}

            agent_a = getattr(p.task_a, "agent_id", None)
            agent_b = getattr(p.task_b, "agent_id", None)
            agent_hetero = (agent_a != agent_b) if (agent_a and agent_b) else False

            feat = compute_pairwise_overlap_features(
                probs_a,
                probs_b,
                issue_text_similarity=float(getattr(p, "issue_text_similarity", 0.0) or 0.0),
                repo_churn_14d=float(getattr(p, "repo_churn_14d", 0.0) or 0.0),
                agent_heterogeneity=agent_hetero,
                duration_overlap_hours=_get_pair_overlap_hours(p),
            )
            feature_rows.append(feat.to_array())

        return np.array(feature_rows, dtype=float) if feature_rows else np.empty((0, 9), dtype=float)

    def fit(self, pairs: List[ConcurrentTaskPair], y: Optional[np.ndarray] = None) -> "TrueFileFootprintOracle":
        if not pairs:
            return self
        X = self._extract_oracle_features(pairs)
        if y is None:
            y = np.array([_get_pair_label(p) for p in pairs])

        self.classifier.fit(X, y)
        self.is_fitted = True
        return self

    def predict_proba(self, pairs: List[ConcurrentTaskPair]) -> np.ndarray:
        if not pairs:
            return np.empty(0, dtype=float)
        X = self._extract_oracle_features(pairs)
        return self.classifier.predict_proba(X)


def _pair_agent_heterogeneity(p: ConcurrentTaskPair) -> float:
    ag_a = getattr(p.task_a, "agent_id", None)
    ag_b = getattr(p.task_b, "agent_id", None)
    return 1.0 if (ag_a and ag_b and ag_a != ag_b) else 0.0


class LogisticRegressionBaseline(BaseConflictBaseline):
    """Standardized logistic regression baseline over Stage 2 pairwise overlap features."""

    def __init__(
        self,
        task_footprints: Optional[Dict[str, Dict[str, float]]] = None,
        text_similarities: Optional[Dict[str, float]] = None,
        repo_churn_map: Optional[Dict[str, float]] = None,
        random_state: int = 42,
    ):
        self.task_footprints = task_footprints or {}
        self.text_similarities = text_similarities or {}
        self.repo_churn_map = repo_churn_map or {}
        self.random_state = random_state
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ])
        self.is_fitted = False

    def _build_feature_matrix(self, pairs: List[ConcurrentTaskPair]) -> np.ndarray:
        if not pairs:
            return np.empty((0, len(STAGE2_FEATURE_COLUMNS)), dtype=float)
        rows = []
        for p in pairs:
            probs_a = self.task_footprints.get(p.task_a.task_id, {})
            probs_b = self.task_footprints.get(p.task_b.task_id, {})
            if not probs_a and not probs_b:
                # Fallback heuristic from tokenized issue text if footprints were omitted
                toks_a = set(tokenize_path_and_text(f"{p.task_a.issue_title} {p.task_a.issue_body}"))
                toks_b = set(tokenize_path_and_text(f"{p.task_b.issue_title} {p.task_b.issue_body}"))
                probs_a = {t: 0.5 for t in toks_a}
                probs_b = {t: 0.5 for t in toks_b}
            feat = compute_pairwise_overlap_features(
                probs_a,
                probs_b,
                issue_text_similarity=float(self.text_similarities.get(p.pair_id, 0.0)),
                repo_churn_14d=float(self.repo_churn_map.get(p.pair_id, self.repo_churn_map.get(p.repo_url, 0.0))),
                agent_heterogeneity=_pair_agent_heterogeneity(p),
                duration_overlap_hours=_get_pair_overlap_hours(p),
            )
            rows.append(feat.to_array())
        return np.array(rows, dtype=float)

    def fit(
        self,
        pairs: List[ConcurrentTaskPair],
        y: Optional[np.ndarray] = None,
        X: Optional[np.ndarray] = None,
    ) -> "LogisticRegressionBaseline":
        if not pairs and X is None:
            return self
        X_mat = X if X is not None else self._build_feature_matrix(pairs)
        if y is None:
            y = np.array([_get_pair_label(p) for p in pairs])
        if len(np.unique(y)) > 1:
            self.pipeline.fit(X_mat, y)
            self.is_fitted = True
        else:
            self._const_prob = float(np.mean(y)) if len(y) > 0 else 0.5
            self.is_fitted = False
        return self

    def predict_proba(
        self,
        pairs: List[ConcurrentTaskPair],
        X: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if not pairs and X is None:
            return np.empty(0, dtype=float)
        X_mat = X if X is not None else self._build_feature_matrix(pairs)
        if not self.is_fitted:
            return np.full(len(X_mat), getattr(self, "_const_prob", 0.5), dtype=float)
        return self.pipeline.predict_proba(X_mat)[:, 1]


class SingleStageNoFootprintBaseline(BaseConflictBaseline):
    """Direct LightGBM conflict classifier using text embeddings and context without Stage 1 file footprints."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        n_pca_components: int = 32,
        repo_churn_map: Optional[Dict[str, float]] = None,
        n_estimators: int = 100,
        random_state: int = 42,
    ):
        self.model_name = model_name
        self.n_pca_components = n_pca_components
        self.repo_churn_map = repo_churn_map or {}
        self.n_estimators = n_estimators
        self.random_state = random_state
        self._embedder = None
        self._emb_cache: Dict[str, np.ndarray] = {}
        self.pca: Optional[PCA] = None
        self.clf: Optional[lgb.LGBMClassifier] = None
        self.is_fitted = False

    def _get_embedder(self):
        if self._embedder is None:
            self._embedder = _get_shared_encoder(self.model_name)
        return self._embedder

    def _encode_tasks(self, pairs: List[ConcurrentTaskPair]) -> Tuple[np.ndarray, np.ndarray]:
        embedder = self._get_embedder()
        missing_tasks: List[TaskRecord] = []
        for p in pairs:
            for t in (p.task_a, p.task_b):
                if t.task_id not in self._emb_cache:
                    missing_tasks.append(t)

        if missing_tasks:
            seen: Set[str] = set()
            unique_missing: List[TaskRecord] = []
            for t in missing_tasks:
                if t.task_id not in seen:
                    seen.add(t.task_id)
                    unique_missing.append(t)
            texts = [f"{t.issue_title} {t.issue_body}".strip() or "empty issue" for t in unique_missing]
            embs = embedder.encode(texts, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
            for t, emb in zip(unique_missing, embs):
                self._emb_cache[t.task_id] = emb

        concats = []
        scalars = []
        for p in pairs:
            ea = self._emb_cache[p.task_a.task_id]
            eb = self._emb_cache[p.task_b.task_id]
            cos_sim = float(np.dot(ea, eb))
            churn = float(self.repo_churn_map.get(p.pair_id, self.repo_churn_map.get(p.repo_url, 0.0)))
            dur = _get_pair_overlap_hours(p)
            hetero = _pair_agent_heterogeneity(p)
            concats.append(np.concatenate([ea, eb]))
            scalars.append([cos_sim, churn, dur, hetero])

        return np.asarray(concats, dtype=np.float32), np.asarray(scalars, dtype=np.float32)

    def fit(self, pairs: List[ConcurrentTaskPair], y: Optional[np.ndarray] = None) -> "SingleStageNoFootprintBaseline":
        if not pairs:
            return self
        if y is None:
            y = np.array([_get_pair_label(p) for p in pairs])

        concats, scalars = self._encode_tasks(pairs)
        n_comp = min(self.n_pca_components, concats.shape[0], concats.shape[1])
        self.pca = PCA(n_components=max(1, n_comp), random_state=self.random_state)
        reduced = self.pca.fit_transform(concats)
        X = np.hstack([reduced, scalars])

        self.clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=self.n_estimators,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=5,
            random_state=self.random_state,
            verbose=-1,
        )
        self.clf.fit(X, y)
        self.is_fitted = True
        return self

    def predict_proba(self, pairs: List[ConcurrentTaskPair]) -> np.ndarray:
        if not pairs:
            return np.empty(0, dtype=float)
        if not self.is_fitted or self.clf is None or self.pca is None:
            raise RuntimeError("SingleStageNoFootprintBaseline must be fitted before predict_proba.")
        concats, scalars = self._encode_tasks(pairs)
        reduced = self.pca.transform(concats)
        X = np.hstack([reduced, scalars])
        return self.clf.predict_proba(X)[:, 1]


class OwhadiKareshkPostExecBaseline(BaseConflictBaseline):
    """Post-execution baseline (Owhadi-Kareshk et al.) using true PR modified file sets."""

    def __init__(self, n_estimators: int = 100, random_state: int = 42):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=random_state)),
            ]
        )
        self.is_fitted = False
        self._const_prob = 0.5

    def _extract_post_exec_features(self, pairs: List[ConcurrentTaskPair]) -> np.ndarray:
        rows = []
        for p in pairs:
            files_a = set(p.task_a.modified_files)
            files_b = set(p.task_b.modified_files)
            inter = files_a & files_b
            union = files_a | files_b

            n_a = float(len(files_a))
            n_b = float(len(files_b))
            overlap_cnt = float(len(inter))
            mod_jaccard = float(len(inter)) / float(len(union)) if union else 0.0
            has_manifest = 1.0 if any(is_manifest_file(f) for f in inter) else 0.0

            exts_a = {Path(f).suffix.lower() for f in files_a if Path(f).suffix}
            exts_b = {Path(f).suffix.lower() for f in files_b if Path(f).suffix}
            ext_union = exts_a | exts_b
            ext_overlap = float(len(exts_a & exts_b)) / float(len(ext_union)) if ext_union else 0.0

            rows.append([n_a, n_b, overlap_cnt, mod_jaccard, has_manifest, ext_overlap])
        return np.asarray(rows, dtype=np.float32) if rows else np.empty((0, 6), dtype=np.float32)

    def fit(self, pairs: List[ConcurrentTaskPair], y: Optional[np.ndarray] = None) -> "OwhadiKareshkPostExecBaseline":
        if not pairs:
            return self
        if y is None:
            y = np.array([_get_pair_label(p) for p in pairs])
        X = self._extract_post_exec_features(pairs)
        if len(np.unique(y)) > 1:
            self.pipeline.fit(X, y)
            self.is_fitted = True
        else:
            self._const_prob = float(np.mean(y)) if len(y) > 0 else 0.5
            self.is_fitted = False
        return self

    def predict_proba(self, pairs: List[ConcurrentTaskPair]) -> np.ndarray:
        if not pairs:
            return np.empty(0, dtype=float)
        X = self._extract_post_exec_features(pairs)
        if not self.is_fitted:
            return np.full(len(X), self._const_prob, dtype=float)
        return self.pipeline.predict_proba(X)[:, 1]
