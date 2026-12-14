"""Automatic document classification (document type).

Weak supervision: EDGAR metadata gives free labels (10-K -> annual_report, 8-K Item 2.02 ->
earnings_release, ...). We train a TF-IDF (word 1-2 grams, sublinear tf) + logistic regression
classifier on chunks, and classify a whole document by averaging the class probabilities of its
first chunks. This lets the system type *uploaded* documents that arrive without metadata.
Evaluation uses leave-one-company-out cross-validation so the model cannot memorise
company-specific wording.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Optional

import numpy as np

FORM_TO_TYPE = {"10-K": "annual_report", "10-K/A": "annual_report", "10-Q": "quarterly_report",
                "8-K": "earnings_release", "XBRL": "financial_facts", "REPORT": "corporate_report",
                "ANNUAL_REPORT": "corporate_report", "PILLAR3": "regulatory_disclosure",
                "CLIMATE": "corporate_report", "SUSTAINABILITY": "corporate_report"}


def label_for(form: Optional[str]) -> Optional[str]:
    return FORM_TO_TYPE.get((form or "").upper())


class DocTypeClassifier:
    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline

        self.pipe = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True),
            LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced"),
        )
        self.fitted = False

    def fit(self, texts: list[str], labels: list[str]) -> "DocTypeClassifier":
        self.pipe.fit(texts, labels)
        self.fitted = True
        return self

    def predict_doc(self, chunk_texts: list[str], max_chunks: int = 8) -> tuple[str, float]:
        if not self.fitted or not chunk_texts:
            return "unknown", 0.0
        probs = self.pipe.predict_proba(chunk_texts[:max_chunks]).mean(axis=0)
        i = int(np.argmax(probs))
        return str(self.pipe.classes_[i]), float(probs[i])

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.pipe, f)

    @classmethod
    def load(cls, path: str | Path) -> "DocTypeClassifier":
        obj = cls()
        if Path(path).exists():
            with open(path, "rb") as f:
                obj.pipe = pickle.load(f)
            obj.fitted = True
        return obj


def evaluate_loco(texts: list[str], labels: list[str], groups: list[str]) -> dict:
    """Leave-one-company-out evaluation. Returns macro-F1 per fold + classification report."""
    from sklearn.metrics import classification_report, f1_score

    texts_a, labels_a, groups_a = np.array(texts, dtype=object), np.array(labels), np.array(groups)
    preds = np.empty_like(labels_a)
    folds = {}
    for g in sorted(set(groups)):
        test = groups_a == g
        if len(set(labels_a[~test])) < 2:
            continue
        clf = DocTypeClassifier().fit(list(texts_a[~test]), list(labels_a[~test]))
        preds[test] = clf.pipe.predict(list(texts_a[test]))
        folds[g] = float(f1_score(labels_a[test], preds[test], average="macro"))
    return {"fold_macro_f1": folds,
            "report": classification_report(labels_a, preds, output_dict=True, zero_division=0)}
