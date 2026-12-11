#!/usr/bin/env python3
"""Extract and cache per-utterance features for the registered datasets.

Standalone extraction: run this once (on the GPU for w2v2) to build the
feature caches, then run ``train.py --no-extract`` as many times as needed
without re-encoding audio. This decouples the two failure modes:

- a dataset whose extraction fails can be re-extracted alone (the exact
  command is printed at the end), without touching the successful caches;
- a crashed training run loses no GPU time, because features were already
  cached by this script.

Caches are keyed by (dataset, sample cap, subsample seed when capped,
feature, w2v2 settings), so different experiments never collide. Already
complete datasets are skipped; ``--force`` recomputes.

Example:
    .venv/bin/python extract_features.py --all --feature w2v2
    .venv/bin/python extract_features.py --datasets "MVDR-KCL" "biosigchall2018" \
        --feature combined --max-samples 500
    .venv/bin/python train.py --train "MVDR-KCL" --test "biosigchall2018" \
        --feature combined --max-samples 500 --no-extract
"""

from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path

import torch

import features
from dataloader import REGISTRY, subsample


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="dataset name(s) to extract; see train.py --list-datasets")
    ap.add_argument("--all", action="store_true",
                    help="extract every registered dataset")
    ap.add_argument("--feature", default="w2v2",
                    choices=["w2v2", "mfcc", "prosody", "combined"])
    ap.add_argument("--max-samples", type=int, default=None,
                    help="stratified per-dataset sample cap; must match the "
                         "train.py run that will read these caches")
    ap.add_argument("--seed", type=int, default=42,
                    help="subsample seed (default 42); only matters with "
                         "--max-samples, and must match train.py")
    ap.add_argument("--device", default=None, help="cuda|cpu (default auto)")
    ap.add_argument("--w2v2-layer", type=int, default=7)
    ap.add_argument("--w2v2-window", type=float, default=features.W2V2_DEFAULT_WINDOW_S,
                    help="0 (default) embeds the whole utterance as in the prior "
                         "notebook (utterances > ~160 s are windowed at 30 s "
                         "automatically); >0 splits every utterance into windows "
                         "of this length")
    ap.add_argument("--w2v2-precision", default="auto",
                    choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--cache-root", default=".")
    ap.add_argument("--force", action="store_true",
                    help="recompute features, ignoring existing caches")
    args = ap.parse_args(argv)
    if args.datasets is None and not args.all:
        raise SystemExit("extract_features.py: give --datasets NAME... or --all")
    return args


def expected_files(args, cache_key: str) -> list[Path]:
    """Cache files this run must provide for ``args.feature`` (one per part;
    ``combined`` = w2v2 + mfcc + prosody)."""
    return [
        features.cache_path(
            args.cache_root, part, cache_key, device=args.device,
            w2v2_layer=args.w2v2_layer, w2v2_window=args.w2v2_window,
            w2v2_precision=args.w2v2_precision,
        )
        for part in features.feature_parts(args.feature)
    ]


def rerun_command(names: list[str], args) -> str:
    """Exact command to re-extract only ``names`` with the same settings."""
    parts = [".venv/bin/python extract_features.py --datasets "
             + " ".join(f'"{n}"' for n in names)]
    parts.append(f"--feature {args.feature}")
    if args.max_samples:
        parts.append(f"--max-samples {args.max_samples}")
    if args.max_samples and args.seed != 42:
        parts.append(f"--seed {args.seed}")
    if args.device:
        parts.append(f"--device {args.device}")
    if args.w2v2_layer != 7:
        parts.append(f"--w2v2-layer {args.w2v2_layer}")
    if args.w2v2_window > 0:
        parts.append(f"--w2v2-window {args.w2v2_window:g}")
    if args.w2v2_precision != "auto":
        parts.append(f"--w2v2-precision {args.w2v2_precision}")
    return " \\\n    ".join(parts)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.datasets:
        unknown = [n for n in args.datasets if n not in REGISTRY]
        if unknown:
            raise SystemExit(f"unknown dataset(s): {unknown}; see train.py --list-datasets")
        names = list(dict.fromkeys(args.datasets))
    else:
        names = list(REGISTRY)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"extracting {args.feature} for {len(names)} dataset(s) on {device}")
    t0 = time.time()
    failed: list[tuple[str, str]] = []
    for i, name in enumerate(names, 1):
        cache_key = features.cache_key_for(name, args.max_samples, seed=args.seed)
        files = expected_files(args, cache_key)
        print(f"\n[{i}/{len(names)}] {name}  (cache: {files[0].name}"
              + (f" +{len(files) - 1} more" if len(files) > 1 else "") + ")")
        dt = time.time()
        try:
            samples = subsample(list(REGISTRY[name][0]()), args.max_samples, seed=args.seed)
            if not args.force and all(f.exists() for f in files):
                print(f"[ok] {name}: {len(samples)} samples already cached, skipped")
                continue
            features.extract(
                samples, args.feature, cache_key,
                device=args.device, w2v2_layer=args.w2v2_layer,
                w2v2_window=args.w2v2_window, w2v2_precision=args.w2v2_precision,
                cache_root=args.cache_root, force=args.force, name=name,
            )
            print(f"[ok] {name}: {len(samples)} samples extracted in {time.time() - dt:.0f}s")
        except Exception as e:  # keep going; report + give rerun command at the end
            failed.append((name, str(e)))
            print(f"[FAIL] {name}: {e}")
            traceback.print_exc()
    ok = len(names) - len(failed)
    print(f"\n{ok}/{len(names)} dataset(s) ok in {time.time() - t0:.0f}s")
    if failed:
        print(f"{len(failed)} dataset(s) FAILED:")
        for name, err in failed:
            print(f"  {name}: {err}")
        print("\nRe-run only the failed ones:\n    "
              + rerun_command([n for n, _ in failed], args))
        raise SystemExit(1)
    print("all dataset(s) ok; run train.py --no-extract with the same "
          f"--feature/--max-samples/--seed settings")


if __name__ == "__main__":
    main()
