"""
Orchestrates evaluation of fine-tuned Wav2Vec2 checkpoints.

Modes
-----
  --mode held-out   Evaluate the fine-tuned model on the 20% val set that
                    the fine-tuner never saw. Uses split.json from the ckpt
                    directory to reconstruct exactly that split.

  --mode lodo       Evaluate the fine-tuned model on the held-out dataset
                    that was excluded during fine-tuning. Uses split.json
                    to identify which dataset was held out.

  --mode direct     Evaluate the fine-tuned model on every dataset
                    (contaminated; sanity check only).

Usage
-----
  # evaluate a single run
  python experiment.py --ckpt-dir checkpoints/wav2vec2_ce/held-out \\
                       --mode held-out

  # evaluate all LODO folds in one pass (writes one row per fold)
  python experiment.py --ckpt-root checkpoints/wav2vec2_ce \\
                       --mode lodo --all-folds

Results are written to results/results_<timestamp>.csv
"""
import argparse
import json
import os
from datetime import datetime
import numpy as np
from tqdm.auto import tqdm

import dataloading as data
from load_finetuned import load_backbone_from_ckpt, load_processor
from evaluation import METRIC_FIELDS, fit_and_evaluate
import csv


# ---------------------------------------------------------------------------
# Split reconstruction
# ---------------------------------------------------------------------------
def load_split(ckpt_dir):
    p = os.path.join(ckpt_dir, "split.json")
    if not os.path.isfile(p):
        raise FileNotFoundError(f"{p} missing — fine-tune must persist split.json")
    with open(p) as f:
        return json.load(f)

def sample_lists_for_held_out(split_meta, all_samples):
    """
    Rebuild the exact (train, test) sample dicts the fine-tuner used.

    LEAKAGE FIX# ... (unchanged docstring)
    """
    by_name = {ds["name"]: ds for ds in all_samples}
    test_key = "test" if "test" in split_meta else "val"

    def filter_ds(ds, wanted_paths):
        wanted = set(wanted_paths)
        keep_idx = [i for i, p in enumerate(ds["samples"]) if p in wanted]
        return {
            "name":    ds["name"],
            "samples": [ds["samples"][i] for i in keep_idx],
            "labels":  [ds["labels"][i]  for i in keep_idx],
            "groups":  [ds["groups"][i]  for i in keep_idx],
        }

    # SKIP-MISSING FIX# split.json is a historical record and may reference
    # datasets absent from the current registry (e.g. filtered by --datasets,
    # or dropped from create_all_samples()). Skip with a warning instead of
    # KeyError-ing on by_name[n].
    def _ds_list(key):
        out = []
        for n, paths in split_meta.get(key, {}).items():
            if n not in by_name:
                print(f"[split] WARNING: {n!r} is in split.json[{key!r}] but "
                      f"not in the current dataset registry; skipping.")
                continue
            out.append(filter_ds(by_name[n], paths))
        return out

    return _ds_list("train"), _ds_list(test_key)

def sample_lists_for_lodo(split_meta, all_samples):
    """
    For LODO, the test set is the whole held-out dataset (its samples are
    already listed in split_meta["val"]). The train pool is everything else.
    """
    held_out = split_meta["held_out"]
    return [ds for ds in all_samples if ds["name"] != held_out], \
           [ds for ds in all_samples if ds["name"] == held_out]


# ---------------------------------------------------------------------------
# Embedding extraction (cached)
# ---------------------------------------------------------------------------
def get_embeddings(sample_lists, backbone, processor, cache_dir=None):
    """
    Extract embeddings for each sample list, optionally caching to .npz
    under `cache_dir` (keyed by dataset name + file count) so repeated
    runs against different classifiers are fast.
    """
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    out = {}
    for ds in tqdm(sample_lists, desc="extract_emb", unit="dataset"):
        cache_key = f"{ds['name']}_{len(ds['samples'])}.npz"
        path = os.path.join(cache_dir, cache_key) if cache_dir else None
        if path and os.path.isfile(path):
            z = np.load(path, allow_pickle=True)
            out[ds["name"]] = {"X": z["X"], "y": z["y"],
                               "groups": z["groups"].tolist(),
                               "files":  z["files"].tolist()}
            continue
        emb = data.extract_emb(ds, backbone, processor)
        out[ds["name"]] = emb
        if path:
            np.savez_compressed(path, X=emb["X"], y=emb["y"],
                                groups=np.array(emb["groups"]),
                                files=np.array(emb["files"]))
    return out


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------
def run_held_out(ckpt_dir, all_samples, backbone, processor, clf_kind, seed,
                 cache_dir=None):
    split_meta = load_split(ckpt_dir)
    # LEAKAGE FIX# read the disjoint `test` bucket (fallback to `val` inside
    # sample_lists_for_held_out for pre-fix checkpoints).
    train_lists, test_lists = sample_lists_for_held_out(split_meta, all_samples)
    train_emb = get_embeddings(train_lists, backbone, processor, cache_dir)
    test_emb  = get_embeddings(test_lists,  backbone, processor, cache_dir)

    train_concat = {
        "X": np.concatenate([e["X"] for e in train_emb.values()]),
        "y": np.concatenate([e["y"] for e in train_emb.values()]),
    }
    test_sets = {name: {"X": e["X"], "y": e["y"]} for name, e in test_emb.items()}
    return fit_and_evaluate(train_concat, test_sets, clf_kind=clf_kind,
                            seed=seed,
                            model_name=os.path.basename(ckpt_dir.rstrip("/")))

def run_lodo(ckpt_dir, all_samples, backbone, processor, clf_kind, seed,
             cache_dir=None):
    split_meta = load_split(ckpt_dir)
    held_out = split_meta["held_out"]
    train_lists, test_lists = sample_lists_for_lodo(split_meta, all_samples)

    # LODO-SKIP FIX# If --datasets filtered out the fold's held-out dataset,
    # there is nothing to test on. Return [] so main() just logs zero rows
    # for this fold instead of KeyError-ing on test_emb[held_out].
    if not test_lists:
        tqdm.write(f"[LODO] {held_out}: held-out dataset not in the current "
                   f"registry (excluded by --datasets?); skipping fold.")
        return []

    train_emb = get_embeddings(train_lists, backbone, processor, cache_dir)
    test_emb  = get_embeddings(test_lists,  backbone, processor, cache_dir)

    train_concat = {
        "X": np.concatenate([e["X"] for e in train_emb.values()]),
        "y": np.concatenate([e["y"] for e in train_emb.values()]),
    }
    test_sets = {held_out: {"X": test_emb[held_out]["X"],
                            "y": test_emb[held_out]["y"]}}
    return fit_and_evaluate(train_concat, test_sets, clf_kind=clf_kind,
                            seed=seed,
                            model_name=os.path.basename(ckpt_dir.rstrip("/")))


def run_direct(ckpt_dir, all_samples, backbone, processor, clf_kind, seed,
               cache_dir=None):
    """
    'Contaminated' fallback — evaluate on every dataset. Useful as a sanity
    check when the split metadata isn't available or when the backbone was
    fine-tuned on the public model only.
    """
    emb = get_embeddings(all_samples, backbone, processor, cache_dir)
    train_concat = {
        "X": np.concatenate([e["X"] for e in emb.values()]),
        "y": np.concatenate([e["y"] for e in emb.values()]),
    }
    test_sets = {name: {"X": e["X"], "y": e["y"]} for name, e in emb.items()}
    return fit_and_evaluate(train_concat, test_sets, clf_kind=clf_kind,
                            seed=seed,
                            model_name=os.path.basename(ckpt_dir.rstrip("/")))


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------
def write_csv(rows, results_dir):
    os.makedirs(results_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(results_dir, f"results_{ts}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in METRIC_FIELDS})
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", help="single run dir, e.g. "
                                       "checkpoints/wav2vec2_ce/held-out")
    ap.add_argument("--ckpt-root", help="parent of many run dirs, for LODO sweep")
    ap.add_argument("--mode", choices=["held-out", "lodo", "direct"],
                    default="held-out")
    ap.add_argument("--all-folds", action="store_true",
                    help="with --mode lodo --ckpt-root, evaluate every lodo-* subdir")
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="restrict evaluation to these dataset names")
    ap.add_argument("--clf", choices=["rf", "lr"], default="rf")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache-dir", default=".emb_cache")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--model-name", default="facebook/wav2vec2-large-xlsr-53")
    args = ap.parse_args()

    all_samples = data.create_all_samples()
    if args.datasets:
        all_samples = [ds for ds in all_samples if ds["name"] in args.datasets]

    # ---- figure out which ckpt dirs to evaluate ----
    if args.all_folds:
        if not args.ckpt_root:
            raise SystemExit("--all-folds requires --ckpt-root")
        ckpt_dirs = sorted(
            os.path.join(args.ckpt_root, d)
            for d in os.listdir(args.ckpt_root)
            if d.startswith("lodo-") and
               os.path.isdir(os.path.join(args.ckpt_root, d))
        )
    else:
        if not args.ckpt_dir:
            raise SystemExit("provide --ckpt-dir (or --all-folds + --ckpt-root)")
        ckpt_dirs = [args.ckpt_dir]

    all_rows = []
    for ckpt_dir in ckpt_dirs:
        tqdm.write(f"[experiment] evaluating {ckpt_dir} (mode={args.mode})")
        if args.mode == "lodo":
            split_meta = load_split(ckpt_dir)
            held_out = split_meta.get("held_out")
            if held_out and held_out not in {ds["name"] for ds in all_samples}:
                tqdm.write(f"[experiment] skipping {ckpt_dir}: held-out dataset "
                           f"{held_out!r} excluded by --datasets")
                continue
        backbone  = load_backbone_from_ckpt(
            os.path.join(ckpt_dir, "best.pt"),
            model_name=args.model_name, device="cuda")
        processor = load_processor(ckpt_dir=ckpt_dir, model_name=args.model_name)

        if args.mode == "held-out":
            rows = run_held_out(ckpt_dir, all_samples, backbone, processor,
                                args.clf, args.seed, args.cache_dir)
        elif args.mode == "lodo":
            rows = run_lodo(ckpt_dir, all_samples, backbone, processor,
                            args.clf, args.seed, args.cache_dir)
        else:
            rows = run_direct(ckpt_dir, all_samples, backbone, processor,
                              args.clf, args.seed, args.cache_dir)
        all_rows.extend(rows)

    out = write_csv(all_rows, args.results_dir)
    tqdm.write(f"[experiment] wrote {len(all_rows)} rows to {out}")


if __name__ == "__main__":
    main()
