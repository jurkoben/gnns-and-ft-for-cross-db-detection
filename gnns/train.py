#!/usr/bin/env python3
"""Train and evaluate graph neural networks for cross-language PD detection.

Implements the README process for a (training dataset, architecture) pair:

1. Load a speech subset and extract per-utterance features (cached).
2. For each of ``--runs`` seeded runs: stratified 80/20 train/held-out split,
   build a cosine KNN graph per split, and train a GNN (per-epoch shuffle,
   dynamic LR via ReduceLROnPlateau on held-out AUC, early stopping).
3. Log held-out metrics, then evaluate the same (unfine-tuned) model on every
   other dataset and log those cross-dataset metrics.

All GNNs are trained identically to keep the field level. Results are
appended (never rewritten) to a per-invocation CSV named with the run start
time (default ``results/results_<YYYYmmdd_HHMMSS>.csv``); rows are written
after every seeded run so partial runs survive crashes, and the Task-4
analyzer aggregates mean/std over the runs.

Example:
    .venv/bin/python train.py --train "MVDR-KCL" --test "biosigchall2018" \
        --arch all --feature mfcc --runs 3 --epochs 50 --max-samples 40
"""

from __future__ import annotations

import argparse
import copy
import csv
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

from dataloader import REGISTRY, subsample
import architectures
import features
from graph import knn_edge_index
from metrics import classification_metrics

FIELDNAMES = [
    "run_id", "dataset_trained", "dataset_tested", "split",
    "roc_auc", "accuracy", "recall", "precision", "f1",
    "balanced_accuracy", "sensitivity", "specificity",
    "true_negatives", "false_positives",
    "epochs", "gnn_architecture", "feature", "description", "timestamp",
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def resolve_device(device: str | None) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def _candidate_caches(name: str, part: str, args) -> dict[tuple[int | None, int | None], Path]:
    """Cache files for (dataset, part, current feature settings) keyed by the
    (sample cap, seed) their file name encodes — any cap/seed, so caches
    built by extract_features.py with different --max-samples/--seed can be
    discovered."""
    ds = features.sanitize(name)
    base = features.cache_path(
        args.cache_root, part, ds, device=args.device,
        w2v2_layer=args.w2v2_layer, w2v2_window=args.w2v2_window,
        w2v2_precision=args.w2v2_precision,
    )
    suffix = base.name[len(ds):]
    pat = re.compile(re.escape(ds) + r"(?:_(\d+)(?:_s(\d+))?)?" + re.escape(suffix))
    out: dict[tuple[int | None, int | None], Path] = {}
    if base.parent.is_dir():
        for f in base.parent.iterdir():
            m = pat.fullmatch(f.name)
            if m:
                out[(int(m.group(1)) if m.group(1) else None,
                     int(m.group(2)) if m.group(2) else None)] = f
    return out


def resolve_cache_files(name: str, args) -> tuple[list[Path], int | None, int | None]:
    """Cache files for ``name`` under the current feature settings.

    Returns ``(files, cap, seed)``. The exact key requested by
    ``--max-samples``/``--seed`` wins; if it is missing, same-settings
    caches built with a different cap/seed are discovered from the cache
    directory and a unique complete match is adopted, so train.py can
    consume whatever extract_features.py produced."""
    parts = features.feature_parts(args.feature)
    combos: dict[tuple[int | None, int | None], dict[str, Path]] = {}
    for p in parts:
        for key, path in _candidate_caches(name, p, args).items():
            combos.setdefault(key, {})[p] = path
    complete = {k: v for k, v in combos.items() if len(v) == len(parts)}

    want = (args.max_samples, args.seed) if args.max_samples else (None, None)
    if want in complete:
        return [complete[want][p] for p in parts], args.max_samples, args.seed

    others = {k: v for k, v in complete.items() if k != want}
    if len(others) == 1:
        (cap, seed), by_part = next(iter(others.items()))
        print(f"note: {name}: using existing cache {by_part[parts[0]].name} "
              f"(built with max_samples={cap}, seed={seed})")
        return [by_part[p] for p in parts], cap, seed

    if others:
        listing = "\n".join(
            f"    {v[parts[0]].name}   (max_samples={k[0]}, seed={k[1]})"
            for k, v in sorted(others.items(),
                               key=lambda kv: (kv[0][0] is None, kv[0][0] or 0))
        )
        raise SystemExit(
            f"--no-extract: several feature caches match dataset {name!r} under the "
            f"current settings; pass the matching --max-samples/--seed:\n{listing}"
        )
    key = features.cache_key_for(name, args.max_samples, seed=args.seed)
    files = [
        features.cache_path(
            args.cache_root, p, key, device=args.device,
            w2v2_layer=args.w2v2_layer, w2v2_window=args.w2v2_window,
            w2v2_precision=args.w2v2_precision,
        )
        for p in parts
    ]
    cmd = (
        ".venv/bin/python extract_features.py --datasets "
        + f'"{name}"'
        + f" --feature {args.feature}"
        + (f" --max-samples {args.max_samples}" if args.max_samples else "")
        + (f" --seed {args.seed}" if args.max_samples and args.seed != 42 else "")
        + (f" --w2v2-layer {args.w2v2_layer}" if args.w2v2_layer != 7 else "")
        + (f" --w2v2-window {args.w2v2_window:g}" if args.w2v2_window > 0 else "")
        + (f" --w2v2-precision {args.w2v2_precision}" if args.w2v2_precision != "auto" else "")
    )
    raise SystemExit(
        f"--no-extract: missing feature cache for dataset {name!r}:\n"
        + "".join(f"    {f}\n" for f in files)
        + "Extract it first:\n    " + cmd
    )


def load_dataset(name: str, args) -> tuple[np.ndarray, np.ndarray, int | None]:
    """Return ``(X, y, cap)`` for a registered dataset: feature-extracted,
    (optionally) subsampled, plus the sample cap the features were built
    with. Features are cached on disk; with ``--no-extract`` the caches
    must already exist (extract_features.py) — a missing exact key resolves
    to a unique same-settings cache (resolve_cache_files)."""
    if name not in REGISTRY:
        raise SystemExit(f"unknown dataset {name!r}; see --list-datasets")
    all_samples = list(REGISTRY[name][0]())
    if args.no_extract:
        files, cap, seed = resolve_cache_files(name, args)
        samples = subsample(all_samples, cap, seed=seed)
        mats = [np.load(f) for f in files]
        X = mats[0] if len(mats) == 1 else np.concatenate(mats, axis=1)
        if X.shape[0] != len(samples):
            raise SystemExit(
                f"--no-extract: {files[0].name} holds {X.shape[0]} rows but {name!r} "
                f"yields {len(samples)} samples (max_samples={cap}, seed={seed}); "
                "the cache was built from different data - re-extract it"
            )
    else:
        cap, seed = args.max_samples, args.seed
        samples = subsample(all_samples, cap, seed=seed)
        cache_key = features.cache_key_for(name, cap, seed=seed)
        X = features.extract(
            samples, args.feature, cache_key,
            device=args.device, w2v2_layer=args.w2v2_layer,
            w2v2_window=args.w2v2_window, w2v2_precision=args.w2v2_precision,
            cache_root=args.cache_root, force=args.force, name=name,
        )
    y = np.array([s["label"] for s in samples], dtype=int)
    return X, y, cap


def stratified_split(X, y, seed: int, test_size: float = 0.2):
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def match_dim(X: np.ndarray, target_dim: int) -> np.ndarray:
    """Pad (right) or truncate a feature matrix to ``target_dim`` columns."""
    d = X.shape[1]
    if d == target_dim:
        return X
    if d < target_dim:
        return np.pad(X, ((0, 0), (0, target_dim - d)), mode="constant")
    return X[:, :target_dim]


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------

def shuffle_graph(x: torch.Tensor, edge_index: torch.Tensor):
    """Randomly permute the nodes and remap the edges to the new order.

    Full-batch training makes this a no-op for permutation-equivariant GNNs,
    but the README requires shuffling each pass and this keeps the path ready
    for mini-batching.
    """
    n = x.size(0)
    # randperm defaults to CPU; build it on x's device so the edge remap
    # indexes tensors that share one device (crashes on CUDA otherwise).
    perm = torch.randperm(n, device=x.device)
    pos = torch.empty_like(perm)
    pos[perm] = torch.arange(n, device=x.device)
    return x[perm], torch.stack([pos[edge_index[0]], pos[edge_index[1]]])


def evaluate(model, x, edge_index, labels, device) -> dict:
    """Held-out/cross metrics for a model on a (feature, graph, labels) set."""
    if isinstance(x, np.ndarray):
        x = torch.tensor(x, dtype=torch.float)
    model.eval()
    with torch.no_grad():
        out = model(x.to(device), edge_index.to(device))
    return classification_metrics(out, labels)


def train_one_run(model, Xtr, ytr, Xval, yval, eit, eiv, args, device):
    """Train for up to ``args.epochs``; restore the best-held-out-AUC weights."""
    model.to(device)
    Xtr_t = torch.tensor(Xtr, dtype=torch.float).to(device)
    ytr_t = torch.tensor(ytr, dtype=torch.long).to(device)
    Xval_t = torch.tensor(Xval, dtype=torch.float).to(device)
    eit = eit.to(device)
    eiv = eiv.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=args.lr_factor, patience=args.lr_patience, min_lr=1e-6
    )

    best_auc = float("-inf")
    best_state = copy.deepcopy(model.state_dict())
    bad_epochs = 0
    epochs_run = 0
    for epoch in range(args.epochs):
        x_sh, ei_sh = shuffle_graph(Xtr_t, eit)
        model.train()
        optimizer.zero_grad()
        out = model(x_sh, ei_sh)
        loss = F.cross_entropy(out, ytr_t)
        loss.backward()
        optimizer.step()
        epochs_run = epoch + 1

        auc = evaluate(model, Xval_t, eiv, yval, device)["roc_auc"]
        improved = np.isfinite(auc) and auc > best_auc
        if np.isfinite(auc):
            scheduler.step(auc)
        if improved:
            best_auc = auc
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break

    model.load_state_dict(best_state)
    return model, epochs_run


# ---------------------------------------------------------------------------
# Result logging
# ---------------------------------------------------------------------------

def _description(args, run: int, seed: int, cap: int | None) -> str:
    parts = [
        f"run={run}", f"seed={seed}", f"lr={args.lr}", f"wd={args.weight_decay}",
        f"epochs_cap={args.epochs}", f"patience={args.patience}",
        f"lr_scheduler=ReduceLROnPlateau(factor={args.lr_factor},patience={args.lr_patience},mode=max)",
        f"graph=cosine-k{args.k}-symmetric-selfloops", f"dropout={args.dropout}",
        f"depth={args.depth}",
    ]
    if args.feature in ("w2v2", "combined"):
        parts.append(f"w2v2_layer={args.w2v2_layer}")
        parts.append("w2v2_window=whole" if args.w2v2_window <= 0 else f"w2v2_window={args.w2v2_window:g}")
        parts.append(f"w2v2_precision={args.w2v2_precision}")
    if cap:
        parts.append(f"max_samples={cap}")
    return " ".join(parts)


def make_row(args, train_name, test_name, split, metrics, epochs, descriptive, run, seed,
             cap: int | None) -> dict:
    return {
        "run_id": f"{args.seed}+{run}",
        "dataset_trained": train_name,
        "dataset_tested": test_name,
        "split": split,
        **metrics,
        "epochs": epochs,
        "gnn_architecture": descriptive,
        "feature": args.feature,
        "description": _description(args, run, seed, cap),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


def append_rows(rows: list[dict], path: str) -> None:
    """Append rows to the results CSV (append-only; header written once)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if new:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def resolve_archs(args) -> list[str]:
    if args.arch == "all":
        return architectures.all_archs()
    return [architectures.arch_name(args.arch)]


def resolve_test_datasets(args) -> list[str]:
    if args.test:
        return list(args.test)
    return [n for n in REGISTRY if n not in args.train]


def run_experiment(args) -> None:
    archs = resolve_archs(args)
    test_datasets = [] if args.no_cross else resolve_test_datasets(args)
    print(f"device={args.device} feature={args.feature} runs={args.runs} epochs={args.epochs} archs={archs}")
    print(f"train={args.train}")
    print(f"test={test_datasets if test_datasets else '(held-out only)'}")

    # Load + cache features for every dataset we will touch (deterministic subsample).
    data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    caps: dict[str, int | None] = {}
    for name in dict.fromkeys(list(args.train) + test_datasets):
        X, y, cap = load_dataset(name, args)
        data[name] = (X, y)
        caps[name] = cap

    # Test graphs depend only on the feature dim (constant here); build once.
    test_graphs: dict[int, dict[str, tuple]] = {}

    for train_name in args.train:
        X, y = data[train_name]
        cap = caps[train_name]
        input_dim = X.shape[1]
        if test_datasets and input_dim not in test_graphs:
            test_graphs[input_dim] = {}
            for t in test_datasets:
                Xt, yt = data[t]
                Xt = match_dim(Xt, input_dim)
                test_graphs[input_dim][t] = (Xt, yt, knn_edge_index(Xt, k=args.k))

        for arch in archs:
            descriptive = f"{architectures.arch_name(arch)}-{args.depth}L"
            for run in range(args.runs):
                seed = args.seed + run
                set_seed(seed)
                Xtr, Xval, ytr, yval = stratified_split(X, y, seed)
                eit = knn_edge_index(Xtr, k=args.k)
                eiv = knn_edge_index(Xval, k=args.k)
                model = architectures.build(arch, input_dim, depth=args.depth, dropout=args.dropout).to(args.device)
                model, epochs_run = train_one_run(model, Xtr, ytr, Xval, yval, eit, eiv, args, args.device)

                rows = []
                held = evaluate(model, Xval, eiv, yval, args.device)
                rows.append(make_row(args, train_name, train_name, "held-out", held, epochs_run, descriptive, run, seed, cap))
                for t in test_datasets:
                    if t == train_name:
                        continue
                    Xt, yt, eit_t = test_graphs[input_dim][t]
                    cross = evaluate(model, Xt, eit_t, yt, args.device)
                    rows.append(make_row(args, train_name, t, "cross", cross, epochs_run, descriptive, run, seed, cap))

                # Append after every seeded run so partial runs survive crashes.
                append_rows(rows, args.results)
                print(f"[{train_name}] {descriptive} run={run} seed={seed} "
                      f"held_auc={held['roc_auc']:.3f} acc={held['accuracy']:.3f} epochs={epochs_run}")
    print(f"done. results -> {args.results}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--train", nargs="+", default=None,
                    help="training dataset name(s); see --list-datasets")
    ap.add_argument("--test", nargs="+", default=None,
                    help="explicit test dataset(s); default: all other registered datasets")
    ap.add_argument("--no-cross", action="store_true",
                    help="skip cross-dataset evaluation (held-out only)")
    ap.add_argument("--arch", default="gcn", help="gcn|gat|sage|mlp|gatedres|all (default gcn)")
    ap.add_argument("--depth", type=int, default=3, help="conv layers (default 3)")
    ap.add_argument("--feature", default="w2v2", choices=["w2v2", "mfcc", "prosody", "combined"])
    ap.add_argument("--runs", type=int, default=5, help="seeded training runs (default 5)")
    ap.add_argument("--epochs", type=int, default=100, help="max epochs (default 100)")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=10, help="early-stop patience on held-out AUC")
    ap.add_argument("--lr-factor", type=float, default=0.5)
    ap.add_argument("--lr-patience", type=int, default=3, help="ReduceLROnPlateau patience")
    ap.add_argument("--seed", type=int, default=42, help="base seed; run i uses seed+i")
    ap.add_argument("--max-samples", type=int, default=None,
                    help="stratified per-dataset sample cap (e.g. for large corpora)")
    ap.add_argument("--device", default=None, help="cuda|cpu (default auto)")
    ap.add_argument("--cache-root", default=".")
    ap.add_argument("--results", default=None,
                    help="results CSV; default results/results_<YYYYmmdd_HHMMSS>.csv "
                         "named with the run start time (one file per invocation; "
                         "rows are appended after each seeded run)")
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--k", type=int, default=5, help="graph k-nearest neighbours")
    ap.add_argument("--w2v2-layer", type=int, default=7, help="wav2vec2 transformer layer")
    ap.add_argument("--w2v2-window", type=float, default=features.W2V2_DEFAULT_WINDOW_S,
                    help="w2v2 window length in seconds; 0 (default) embeds the whole "
                         "utterance as in the prior notebook (utterances > ~160 s are "
                         "windowed at 30 s automatically); >0 splits every utterance "
                         "into windows of this length")
    ap.add_argument("--w2v2-precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"],
                    help="w2v2 inference dtype (auto: bf16 on CUDA, fp32 on CPU)")
    ap.add_argument("--no-extract", action="store_true",
                    help="never compute features; fail fast if a cache file is missing "
                         "(run extract_features.py first)")
    ap.add_argument("--force", action="store_true", help="recompute features, ignoring cache")
    ap.add_argument("--list-datasets", action="store_true", help="print registered dataset names")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.list_datasets:
        for name in REGISTRY:
            print(name)
        return
    if not args.train:
        raise SystemExit("train.py: --train is required (or use --list-datasets)")
    args.device = resolve_device(args.device)
    if args.results is None:
        args.results = f"results/results_{datetime.now():%Y%m%d_%H%M%S}.csv"
    run_experiment(args)


if __name__ == "__main__":
    main()
