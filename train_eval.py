"""
Two experiment modes:

  --mode split   : per-dataset 80/20 (stratified, or grouped if `groups` present),
                   then concatenate.
  --mode lodo    : leave-one-dataset-out. For each dataset D in the registry,
                   train on all other datasets, test on D. Report per-fold
                   and mean metrics.

Embeddings are extracted from a fine-tuned checkpoint via load_finetuned.py.
"""
import argparse
import os
import numpy as np
from tqdm.auto import tqdm
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             classification_report, confusion_matrix)

import dataloading as data
from load_finetuned import load_backbone_from_ckpt, load_processor


# ---------------------------------------------------------------------------
# Splitting helpers
# ---------------------------------------------------------------------------
def split_one(dataset, test_size=0.2, seed=42):
    """Split a single dataset dict into (train, test) dicts."""
    X, y = dataset["X"], dataset["y"]
    groups = dataset.get("groups")

    if groups is not None and len(np.unique(groups)) > 1:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size,
                                random_state=seed)
        tr, te = next(gss.split(X, y, groups=groups))
    else:
        strat = y if len(np.unique(y)) == 2 else None
        tr, te = train_test_split(
            np.arange(len(y)), test_size=test_size,
            random_state=seed, stratify=strat)

    def _sub(d, idx):
        return {
            "name":   d["name"],
            "X":      d["X"][idx],
            "y":      d["y"][idx],
            "groups": None if d.get("groups") is None else d["groups"][idx],
            "files":  [d["files"][i] for i in idx] if d.get("files") else None,
        }
    return _sub(dataset, tr), _sub(dataset, te)


def build_split_experiment(datasets, test_size=0.2, seed=42):
    """Per-dataset 80/20 -> concat. Returns train/test dicts + per-dataset test."""
    X_tr, y_tr, ds_tr = [], [], []
    X_te, y_te, ds_te = [], [], []
    per_ds_test = {}
    for name, d in tqdm(datasets.items(), desc="split", unit="dataset"):
        tr, te = split_one(d, test_size=test_size, seed=seed)
        tqdm.write(f"[split] {name}: train={len(tr['y'])} test={len(te['y'])} "
                   f"(pos_train={int(tr['y'].sum())}, "
                   f"pos_test={int(te['y'].sum())})")
        X_tr.append(tr["X"]); y_tr.append(tr["y"])
        X_te.append(te["X"]); y_te.append(te["y"])
        ds_tr.extend([name] * len(tr["y"]))
        ds_te.extend([name] * len(te["y"]))
        per_ds_test[name] = te
    return {
        "train": {"X": np.concatenate(X_tr), "y": np.concatenate(y_tr),
                  "dataset": np.array(ds_tr)},
        "test":  {"X": np.concatenate(X_te), "y": np.concatenate(y_te),
                  "dataset": np.array(ds_te)},
        "per_ds_test": per_ds_test,
    }


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------
def make_classifier(kind="rf"):
    if kind == "rf":
        return RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1,
            class_weight="balanced")
    if kind == "lr":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=2000, class_weight="balanced", n_jobs=-1)),
        ])
    raise ValueError(f"unknown classifier: {kind}")


def evaluate_one(clf, X, y, tag="test"):
    y_pred = clf.predict(X)
    acc = accuracy_score(y, y_pred)
    f1 = f1_score(y, y_pred)
    try:
        y_score = clf.predict_proba(X)[:, 1]
        auc = roc_auc_score(y, y_score)
    except (ValueError, AttributeError):
        auc = float("nan")
    cm = confusion_matrix(y, y_pred, labels=[0, 1])
    tqdm.write(f"  [{tag}] n={len(y)} acc={acc:.4f} f1={f1:.4f} auc={auc:.4f} "
               f"cm={cm.tolist()}")
    return {"n": len(y), "acc": acc, "f1": f1, "auc": auc, "cm": cm}


# ---------------------------------------------------------------------------
# Mode 1: per-dataset 80/20
# ---------------------------------------------------------------------------
def run_split(datasets, clf_kind="rf", test_size=0.2, seed=42):
    exp = build_split_experiment(datasets, test_size=test_size, seed=seed)
    clf = make_classifier(clf_kind)
    tqdm.write(f"[split] fitting {clf_kind} on "
               f"{len(exp['train']['y'])} train rows")
    clf.fit(exp["train"]["X"], exp["train"]["y"])

    results = {"combined": evaluate_one(
        clf, exp["test"]["X"], exp["test"]["y"], tag="combined")}
    tqdm.write("[split] per-dataset test results:")
    for name, d in exp["per_ds_test"].items():
        if len(d["y"]) == 0:
            continue
        results[name] = evaluate_one(clf, d["X"], d["y"], tag=name)

    # Print report for the combined test set
    y_pred = clf.predict(exp["test"]["X"])
    tqdm.write("[split] combined classification report:\n" +
               classification_report(exp["test"]["y"], y_pred,
                                     target_names=["HC", "PD"]))
    return results


# ---------------------------------------------------------------------------
# Mode 2: LODO
# ---------------------------------------------------------------------------
def run_lodo(datasets, clf_kind="rf"):
    """
    For each held-out dataset D:
      train on concatenation of all other datasets,
      test on D (the *whole* D, no 80/20 inside — since the point of LODO
      is to measure cross-corpus generalisation and any leakage inside D
      is a separate concern, handled by `groups` splitting *inside*
      run_lodo_within if you want).
    """
    fold_results = {}
    for held_out in tqdm(list(datasets.keys()), desc="LODO", unit="fold"):
        train_sets = [datasets[n] for n in datasets if n != held_out]
        X_train = np.concatenate([d["X"] for d in train_sets], axis=0)
        y_train = np.concatenate([d["y"] for d in train_sets], axis=0)
        X_test = datasets[held_out]["X"]
        y_test = datasets[held_out]["y"]

        if len(np.unique(y_train)) < 2:
            tqdm.write(f"[LODO] skipping {held_out}: "
                       f"train has <2 classes")
            continue

        clf = make_classifier(clf_kind)
        clf.fit(X_train, y_train)
        tqdm.write(f"[LODO] fold '{held_out}': "
                   f"train={len(y_train)} test={len(y_test)}")
        fold_results[held_out] = evaluate_one(clf, X_test, y_test,
                                              tag=f"LODO:{held_out}")

    # Summary
    if fold_results:
        mean_acc = np.mean([r["acc"] for r in fold_results.values()])
        mean_f1  = np.nanmean([r["f1"]  for r in fold_results.values()])
        mean_auc = np.nanmean([r["auc"] for r in fold_results.values()])
        tqdm.write(f"[LODO] mean acc={mean_acc:.4f} "
                   f"f1={mean_f1:.4f} auc={mean_auc:.4f}")
    return fold_results


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True,
                    help="path to best.pt from fine-tuning")
    ap.add_argument("--model-name", default="facebook/wav2vec2-large-xlsr-53")
    ap.add_argument("--mode", choices=["split", "lodo"], default="split")
    ap.add_argument("--clf", choices=["rf", "lr"], default="rf")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tqdm.write(f"[main] loading backbone from {args.ckpt}")
    backbone = load_backbone_from_ckpt(
        args.ckpt, model_name=args.model_name, device="cuda")
    processor = load_processor(
        ckpt_dir=os.path.dirname(args.ckpt), model_name=args.model_name)

    tqdm.write("[main] building datasets ...")
    datasets = data.extract_emb_all(data.create_all_samples(), backbone, processor)

    if args.mode == "split":
        results = run_split(datasets, clf_kind=args.clf,
                            test_size=args.test_size, seed=args.seed)
    else:
        results = run_lodo(datasets, clf_kind=args.clf)

    print("\n=== FINAL RESULTS ===")
    for k, v in results.items():
        print(f"{k:>12s}: {v}")


if __name__ == "__main__":
    main()
