"""
Traditional ML baselines for crisis tweet classification.

Models:
    - Majority baseline (predict most frequent class)
    - TF-IDF + Logistic Regression
    - TF-IDF + Linear SVM

All models operate on text input and output label predictions.
"""

from typing import List, Tuple, Optional, Dict, Any
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from collections import Counter


class MajorityBaseline:
    """Baseline that always predicts the most common training class."""

    def __init__(self):
        self.majority_label: Optional[str] = None

    def fit(self, texts: List[str], labels: List[str]) -> "MajorityBaseline":
        counts = Counter(labels)
        self.majority_label = counts.most_common(1)[0][0]
        return self

    def predict(self, texts: List[str]) -> List[str]:
        if self.majority_label is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return [self.majority_label] * len(texts)

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Return dummy probabilities (1.0 for majority class)."""
        raise NotImplementedError("Majority baseline does not support probability output")


class TfidfLogisticRegression:
    """TF-IDF vectorizer + Logistic Regression pipeline."""

    def __init__(
        self,
        max_features: int = 5000,
        ngram_range: Tuple[int, int] = (1, 2),
        C: float = 1.0,
        max_iter: int = 1000,
        random_state: int = 42,
    ):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state
        self.pipeline: Optional[Pipeline] = None
        self.classes_: Optional[np.ndarray] = None

    def fit(self, texts: List[str], labels: List[str]) -> "TfidfLogisticRegression":
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=self.max_features,
                ngram_range=self.ngram_range,
                stop_words="english",
                max_df=0.9,
                min_df=2,
                sublinear_tf=True,
            )),
            ("clf", LogisticRegression(
                C=self.C,
                max_iter=self.max_iter,
                random_state=self.random_state,
                multi_class="ovr",
                class_weight="balanced",
            )),
        ])
        self.pipeline.fit(texts, labels)
        self.classes_ = self.pipeline.named_steps["clf"].classes_
        return self

    def predict(self, texts: List[str]) -> List[str]:
        if self.pipeline is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.pipeline.predict(texts).tolist()

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        if self.pipeline is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.pipeline.predict_proba(texts)


class TfidfLinearSVM:
    """TF-IDF vectorizer + Linear SVM pipeline."""

    def __init__(
        self,
        max_features: int = 5000,
        ngram_range: Tuple[int, int] = (1, 2),
        C: float = 1.0,
        max_iter: int = 2000,
        random_state: int = 42,
    ):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state
        self.pipeline: Optional[Pipeline] = None
        self.classes_: Optional[np.ndarray] = None

    def fit(self, texts: List[str], labels: List[str]) -> "TfidfLinearSVM":
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=self.max_features,
                ngram_range=self.ngram_range,
                stop_words="english",
                max_df=0.9,
                min_df=2,
                sublinear_tf=True,
            )),
            ("clf", LinearSVC(
                C=self.C,
                max_iter=self.max_iter,
                random_state=self.random_state,
                class_weight="balanced",
                dual=False,  # faster for n_samples > n_features
            )),
        ])
        self.pipeline.fit(texts, labels)
        self.classes_ = self.pipeline.named_steps["clf"].classes_
        return self

    def predict(self, texts: List[str]) -> List[str]:
        if self.pipeline is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.pipeline.predict(texts).tolist()

    def decision_function(self, texts: List[str]) -> np.ndarray:
        if self.pipeline is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.pipeline.decision_function(texts)
