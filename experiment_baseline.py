# experiment_baseline.py
"""
Baseline evaluation: public XLSR-53 backbone, same split.json as the
fine-tuned runs, no fine-tuning. Reuses everything from experiment.py
except the backbone loader.
"""
import argparse
import os
import numpy as np
from tqdm.auto import tqdm
import transformers
transformers.logging.set_verbosity_error()

from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor

import dataloading as data
from evaluation import METRIC_FIELDS, fit_and_evaluate
from experiment import (load_split, sample_lists_for_held_out,
                        sample_lists_for_lodo, get_embeddings,
                        write_csv)
from load_finetuned import load_processor

MODEL_NAME = "facebook/wav2vec2-large-xlsr-53"


def load_public_backbone(model_name=MODEL_NAME, device="cuda"):
    """Public XLSR-53 backbone, eval mode, no grad."""
    return Wav2Vec2Model.from_pretrained(model_name).to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", help="run dir (only split.json is used)")
    ap.add_argument("--ckpt-root", help="parent of many lodo-* dirs")
    ap.add_argument("--mode", choices=["held-out", "lodo"], default="lodo")
    ap.add_argument("--all-folds", action="store_true")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--clf", choices=["rf", "lr"], default="rf")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache-dir", default=".emb_cache_public")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--model-name", default=MODEL_NAME)
    args = ap.parse_args()

    all_samples = data.create_all_samples()
    if args.datasets:
        all_samples = [ds for ds in all_samples if ds["name"] in args.datasets]

    # ---- backbone & processor ----
    backbone = load_public_backbone(args.model_name, device="cuda")
    # Take the processor from an existing fine-tuned run so it's byte-identical.
    # (All folds saved the same one, so any fold works.)
    processor = load_processor(
        ckpt_dir=os.path.join("checkpoints/wav2vec2_ce",
                              "lodo-torgo"),   # adjust to any existing fold
        model_name=args.model_name)

    # ---- enumerate ckpt dirs (only split.json is read) ----
    if args.all_folds:
        ckpt_dirs = sorted(
            os.path.join(args.ckpt_root, d)
            for d in os.listdir(args.ckpt_root)
            if d.startswith("lodo-") and
               os.path.isdir(os.path.join(args.ckpt_root, d)))
    else:
        ckpt_dirs = [args.ckpt_dir]

    all_rows = []
    for ckpt_dir in ckpt_dirs:
        split_meta = load_split(ckpt_dir)
        if args.mode == "held-out":
            train_lists, val_lists = sample_lists_for_held_out(
                split_meta, all_samples)
            train_emb = get_embeddings(train_lists, backbone, processor,
                                       args.cache_dir)
            val_emb = get_embeddings(val_lists, backbone, processor,
                                     args.cache_dir)
            train_concat = {
                "X": np.concatenate([e["X"] for e in train_emb.values()
                                     if e["X"].size > 0]),
                "y": np.concatenate([e["y"] for e in train_emb.values()
                                     if e["y"].size > 0]),
            }
            test_sets = {n: {"X": e["X"], "y": e["y"]}
                         for n, e in val_emb.items() if e["X"].size > 0}
        else:
            train_lists, test_lists = sample_lists_for_lodo(
                split_meta, all_samples)
            train_emb = get_embeddings(train_lists, backbone, processor,
                                       args.cache_dir)
            test_emb = get_embeddings(test_lists, backbone, processor,
                                      args.cache_dir)
            held_out = split_meta["held_out"]
            train_concat = {
                "X": np.concatenate([e["X"] for e in train_emb.values()
                                     if e["X"].size > 0]),
                "y": np.concatenate([e["y"] for e in train_emb.values()
                                     if e["y"].size > 0]),
            }
            test_sets = {held_out: {"X": test_emb[held_out]["X"],
                                    "y": test_emb[held_out]["y"]}}

        model_tag = f"baseline-{os.path.basename(ckpt_dir.rstrip('/'))}"
        rows = fit_and_evaluate(train_concat, test_sets,
                                clf_kind=args.clf, seed=args.seed,
                                model_name=model_tag)
        all_rows.extend(rows)

    out = write_csv(all_rows, args.results_dir)
    tqdm.write(f"[baseline] wrote {len(all_rows)} rows to {out}")


if __name__ == "__main__":
    main()
