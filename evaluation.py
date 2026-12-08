# evaluation.py
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             roc_auc_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

METRIC_FIELDS = ["dataset_name", "model_name", "n_test",
                 "accuracy", "balanced_accuracy", "auc_roc",
                 "precision", "specificity", "sensitivity", "recall",
                 "f1_score", "tp", "tn", "fp", "fn"]


def make_classifier(kind="rf", seed=42):
    if kind == "rf":
        return RandomForestClassifier(
            n_estimators=200, random_state=seed, n_jobs=-1,
            class_weight="balanced")
    if kind == "lr":
        return Pipeline([("scaler", StandardScaler()),
                         ("clf", LogisticRegression(
                             max_iter=2000, class_weight="balanced", n_jobs=-1))])
    raise ValueError(kind)


def compute_metrics(y_true, y_pred, y_score=None):
    """
    sensitivity = recall for the positive (PD) class = TP / (TP + FN)
    specificity = recall for the negative (HC) class = TN / (TN + FP)
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "n_test":             int(len(y_true)),
        "accuracy":           accuracy_score(y_true, y_pred),
        "balanced_accuracy":  balanced_accuracy_score(y_true, y_pred),
        "precision":          precision_score(y_true, y_pred, zero_division=0),
        "sensitivity":        tp / max(tp + fn, 1),      # == recall
        "specificity":        tn / max(tn + fp, 1),
        "recall":             recall_score(y_true, y_pred, zero_division=0),
        "f1_score":           f1_score(y_true, y_pred, zero_division=0),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }
    if y_score is not None:
        try:
            out["auc_roc"] = roc_auc_score(y_true, y_score)
        except ValueError:
            out["auc_roc"] = float("nan")
    else:
        out["auc_roc"] = float("nan")
    return out


def fit_and_evaluate(train_emb, test_sets_by_name, clf_kind="rf", seed=42,
                     model_name="wav2vec2_ce"):
    """
    train_emb:  {"X", "y"} for the classifier's training data (concatenated).
    test_sets_by_name: {name: {"X", "y"}} — one entry per dataset to report.
    Returns list of dicts (one per row of the CSV).
    """
    clf = make_classifier(clf_kind, seed)
    clf.fit(train_emb["X"], train_emb["y"])
    rows = []
    for name, d in test_sets_by_name.items():
        if len(d["y"]) == 0:
            continue
        y_pred = clf.predict(d["X"])
        try:
            y_score = clf.predict_proba(d["X"])[:, 1]
        except AttributeError:
            y_score = None
        m = compute_metrics(d["y"], y_pred, y_score)
        rows.append({"dataset_name": name, "model_name": model_name, **m})
    return rows
