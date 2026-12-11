"""Per-utterance feature extraction: audio file -> single fixed-size vector.

Features (per the README guidance to reuse previously tried approaches):

- ``w2v2``: wav2vec2-large-xlsr-53 transformer-layer embedding (1024-d),
  masked mean-pooled over frames. Parity with the prior notebook
  (``w2v27l`` = transformer layer 7, whole-file mean).

  By default the whole utterance is embedded in one forward pass
  (``w2v2_window <= 0``), exactly as in the prior research. Utterances
  whose conv-stack output would exceed ``W2V2_WHOLE_MAX_FRAMES`` frames
  (~160 s at 16 kHz; attention memory grows with the square of the frame
  count, so a 2 h recording is infeasible on a 24 GB GPU) are instead
  split into ``W2V2_FALLBACK_WINDOW_S``-second windows, and a warning
  names the affected files. With ``w2v2_window > 0`` every utterance is
  split into windows of that length and the window embeddings are combined
  with a frame-count-weighted mean. In both modes segments are batched
  (longest first) so the padded sample count per batch stays within a fixed
  budget and peak memory is independent of utterance length. On CUDA the
  forward runs under ``torch.autocast`` in bfloat16 by default
  (``w2v2_precision``); CPU runs float32.
- ``mfcc``: 20 MFCC coefficients -> mean + std over time (40-d).
- ``prosody``: Praat F0 statistics, relative jitter, amplitude stats and
  duration (8-d).
- ``combined``: concatenation of the three above (single homogeneous vector;
  heterogeneous graphs are a Task-3 extension, not needed here).

Results are cached under ``embeddings_cache/`` (w2v2) and ``features_cache/``
(everything else), both git-ignored, so repeated runs reuse them. The cache
key embeds the dataset name, the sample cap (and the subsample seed, when a
cap is set) and (for w2v2) the layer, the window mode and the inference
precision, so different subsets or settings never collide.

Extraction is meant to run once and be reused: ``extract_features.py``
builds the caches and ``train.py --no-extract`` only reads them, so a
crashed training run never wastes GPU time on audio that is already cached.
"""

from __future__ import annotations

import re
from pathlib import Path

import librosa
import numpy as np
import torch

W2V2_MODEL_NAME = "facebook/wav2vec2-large-xlsr-53"
W2V2_DEFAULT_WINDOW_S = 0.0  # 0 = embed the whole utterance (prior-notebook parity)
W2V2_FALLBACK_WINDOW_S = 30.0  # window used when an utterance is too long to embed whole
W2V2_WHOLE_MAX_FRAMES = 8000  # conv-stack frame cap for whole embeddings (~160 s @ 16 kHz)
W2V2_WHOLE_BATCH_SAMPLES = 960_000  # padded-sample budget per batch in whole mode
BASE_FEATURES = ("w2v2", "mfcc", "prosody")
COMBINED_PARTS = ("w2v2", "mfcc", "prosody")

# Lazy module-level singleton so the ~317M-parameter model
# (~1.3 GB in float32) loads once per process.
_W2V2_MODEL = None
_W2V2_FE = None


def _w2v2_model_and_fe(device: str):
    global _W2V2_MODEL, _W2V2_FE
    if _W2V2_MODEL is None:
        from transformers import AutoModel, Wav2Vec2FeatureExtractor

        _W2V2_MODEL = AutoModel.from_pretrained(W2V2_MODEL_NAME)
        _W2V2_FE = Wav2Vec2FeatureExtractor.from_pretrained(W2V2_MODEL_NAME)
    _W2V2_MODEL.to(device).eval()
    return _W2V2_MODEL, _W2V2_FE


def _w2v2_frame_count(n_samples: int, model) -> int:
    """Number of feature-extractor output frames for a non-padded input of
    ``n_samples`` samples. Mirrors the model's own conv-length formula
    (``(L - k) // s + 1`` per layer; the wav2vec2 conv stack has no
    padding); verified against the real extractor in the smoke test."""
    t = int(n_samples)
    for kernel, stride in zip(model.config.conv_kernel, model.config.conv_stride):
        if t < kernel:
            return 0
        t = (t - kernel) // stride + 1
    return t


def _w2v2_dtype(precision: str, device: str) -> torch.dtype:
    """Resolve ``precision`` (auto/bf16/fp16/fp32) to a compute dtype."""
    if precision == "auto":
        return torch.bfloat16 if device.startswith("cuda") else torch.float32
    table = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    if precision not in table:
        raise ValueError(f"unknown w2v2 precision {precision!r}; use auto, bf16, fp16 or fp32")
    dt = table[precision]
    if dt is not torch.float32 and not device.startswith("cuda"):
        raise ValueError(f"w2v2 precision {precision!r} requires a CUDA device; CPU runs float32")
    return dt


_W2V2_DTYPE_TAG = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}


def _masked_mean_pool(hidden: torch.Tensor, frame_lengths: torch.Tensor) -> torch.Tensor:
    """Mean-pool frame-level ``hidden`` (B, T, D) over the frames each item
    actually covers, given the exact per-item frame counts (B,)."""
    B, T, _D = hidden.shape
    frame_lengths = frame_lengths.clamp(max=T)
    idx = torch.arange(T, device=hidden.device).unsqueeze(0)
    frame_mask = (idx < frame_lengths.unsqueeze(1)).unsqueeze(-1).to(hidden.dtype)
    return (hidden * frame_mask).sum(dim=1) / frame_mask.sum(dim=1).clamp(min=1e-6)


def _extract_w2v2(
    paths,
    device: str,
    layer: int,
    sr: int,
    window_s: float = W2V2_DEFAULT_WINDOW_S,
    precision: str = "auto",
    label: str = "",
) -> np.ndarray:
    """Memory-bounded w2v2 extraction, whole-utterance by default.

    ``window_s <= 0`` (default): each utterance is embedded whole, as in
    the prior notebook. Utterances whose conv-stack output would exceed
    ``W2V2_WHOLE_MAX_FRAMES`` frames (~160 s) cannot be embedded whole
    within the 24 GB budget, so they are automatically split into
    ``W2V2_FALLBACK_WINDOW_S``-second windows and a warning names the
    affected files. ``window_s > 0``: every utterance is split into
    windows of that length. In both modes segment embeddings are
    masked-mean-pooled and combined per utterance with a frame-count-weighted
    mean (exact when an utterance is a single segment), and segments are
    batched (longest first) so the padded sample count per batch stays
    within a fixed budget — peak memory is independent of utterance length.
    """
    import time

    import soundfile as sf

    model, fe = _w2v2_model_and_fe(device)
    dtype = _w2v2_dtype(precision, device)
    tag = _W2V2_DTYPE_TAG[dtype]

    whole = window_s <= 0
    win = max(1, int(round((W2V2_FALLBACK_WINDOW_S if whole else window_s) * sr)))

    # Pass 1: sample lengths from file headers (no decode), then schedule
    # the segments as (utterance_idx, start_sample, end_sample).
    segments = []
    fell_back = set()
    for ui, p in enumerate(paths):
        try:
            n = int(round(float(sf.info(p).duration) * sr))
        except Exception:
            n = 2 * win  # unreadable header: schedule conservatively
        if n <= 0:
            continue
        if whole and _w2v2_frame_count(n, model) > W2V2_WHOLE_MAX_FRAMES:
            fell_back.add(p)
        step = n if whole and p not in fell_back else win
        for start in range(0, n, step):
            segments.append((ui, start, min(n, start + step)))
    if not segments:
        return np.zeros((0, model.config.hidden_size), dtype=np.float32)
    if fell_back:
        names = ", ".join(Path(p).name for p in sorted(fell_back)[:5])
        more = f" (+{len(fell_back) - 5} more)" if len(fell_back) > 5 else ""
        limit_s = W2V2_WHOLE_MAX_FRAMES * 320 // sr
        print(
            f"  [w2v2] WARNING: {len(fell_back)} utterance(s) exceed ~{limit_s}s "
            f"(whole-embedding frame cap {W2V2_WHOLE_MAX_FRAMES}) and are windowed "
            f"at {W2V2_FALLBACK_WINDOW_S:g}s instead: {names}{more}"
        )

    # Longest first, then batch so that len(batch) * max_len <= budget.
    segments.sort(key=lambda s: -(s[2] - s[1]))
    budget = W2V2_WHOLE_BATCH_SAMPLES if whole else 2 * win
    batches, i = [], 0
    while i < len(segments):
        size = max(1, budget // (segments[i][2] - segments[i][1]))
        batches.append(segments[i : i + size])
        i += size

    label = f"[w2v2:{label}]" if label else "[w2v2]"
    mode = "whole" if whole else f"windowed <= {window_s:g}s"
    print(
        f"{label} {len(paths)} utterances -> {len(segments)} segments [{mode}], "
        f"{len(batches)} batches, precision={tag}, device={device}"
    )
    t0 = time.time()
    log_every = max(1, len(batches) // 40)

    dim = model.config.hidden_size
    acc = np.zeros((len(paths), dim), dtype=np.float64)
    wsum = np.zeros(len(paths), dtype=np.float64)

    for bi, batch in enumerate(batches):
        # Load only the files this batch needs; re-derive the actual slices
        # (the schedule used header durations, off by at most ~1 sample).
        loaded = {}
        segs = []
        seg_utt = []
        for ui, start, end in batch:
            if ui not in loaded:
                loaded[ui] = librosa.load(paths[ui], sr=sr, mono=True)[0]
            y = loaded[ui]
            end = min(end, len(y))
            if end > start:
                seg = y[start:end]
                if _w2v2_frame_count(len(seg), model) > 0:  # too short for the conv stack
                    segs.append(seg)
                    seg_utt.append(ui)
        if not segs:
            continue
        inputs = fe(segs, sampling_rate=sr, return_tensors="pt", padding=True)
        frame_counts = torch.tensor(
            [_w2v2_frame_count(len(s), model) for s in segs], dtype=torch.long
        )
        with torch.no_grad():
            if dtype is torch.float32:
                out = model(inputs.input_values.to(device), output_hidden_states=True)
            else:
                with torch.autocast(device_type="cuda", dtype=dtype):
                    out = model(inputs.input_values.to(device), output_hidden_states=True)
            hidden = out.hidden_states[layer].to("cpu", dtype=torch.float32)
        pooled = _masked_mean_pool(hidden, frame_counts)
        for ui, w, e in zip(seg_utt, frame_counts, pooled):
            wf = w.item()
            if wf > 0:
                acc[ui] += wf * e.numpy()
                wsum[ui] += wf
        if (bi + 1) % log_every == 0 or bi + 1 == len(batches):
            print(f"  {label} batch {bi + 1}/{len(batches)}  ({time.time() - t0:.0f}s elapsed)")

    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(wsum[:, None] > 0, acc / np.maximum(wsum, 1.0)[:, None], 0.0)
    return out.astype(np.float32)


def _extract_mfcc(path: str, sr: int, n_mfcc: int = 20) -> np.ndarray:
    y, _ = librosa.load(path, sr=sr, mono=True)
    m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.concatenate([m.mean(axis=1), m.std(axis=1)])


def _extract_prosody(path: str, sr: int) -> np.ndarray:
    """Praat pitch-based features: F0 stats (5), relative jitter (1),
    short-time RMS std as a shimmer proxy (1) and duration (1) -> 8 dims.
    Unvoiced files yield zeros for the F0/jitter entries."""
    import parselmouth

    y, _ = librosa.load(path, sr=sr, mono=True)
    snd = parselmouth.Sound(y, sr)
    feats = np.zeros(8)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=50, pitch_ceiling=600)
    freq = np.asarray(pitch.selected_array["frequency"], dtype=float)
    voiced = freq[freq > 0]
    if len(voiced) > 0:
        feats[0] = np.median(voiced)
        feats[1] = np.mean(voiced)
        feats[2] = np.std(voiced)
        feats[3] = np.min(voiced)
        feats[4] = np.max(voiced)
        if len(voiced) > 1:
            feats[5] = np.mean(np.abs(np.diff(voiced))) / (np.mean(voiced) + 1e-6)
    win = max(1, int(0.01 * sr))
    if len(y) >= win:
        n = len(y) // win
        env = np.sqrt((y[: n * win].reshape(n, win) ** 2).mean(axis=1))
        feats[6] = np.std(env)
    feats[7] = float(snd.duration)
    return feats


def _compute_base(
    paths, feature: str, device: str, w2v2_layer: int,
    w2v2_window: float, w2v2_precision: str, sr: int, label: str = "",
) -> np.ndarray:
    if feature == "w2v2":
        return _extract_w2v2(paths, device, w2v2_layer, sr, w2v2_window, w2v2_precision, label)
    if feature == "mfcc":
        return np.vstack([_extract_mfcc(p, sr) for p in paths])
    if feature == "prosody":
        return np.vstack([_extract_prosody(p, sr) for p in paths])
    raise ValueError(f"unknown base feature: {feature!r}")


def _cache_path(
    cache_root: Path, feature: str, cache_key: str, w2v2_layer: int,
    w2v2_window: float, w2v2_precision_tag: str,
) -> Path:
    if feature == "w2v2":
        win_tag = "whole" if w2v2_window <= 0 else f"win{w2v2_window:g}"
        return (
            Path(cache_root) / "embeddings_cache"
            / f"{cache_key}_w2v2_l{w2v2_layer}_{win_tag}_{w2v2_precision_tag}.npy"
        )
    return Path(cache_root) / "features_cache" / f"{cache_key}_{feature}.npy"


def sanitize(name: str) -> str:
    """Filesystem-safe key from a dataset name."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def feature_parts(feature: str) -> list[str]:
    """Base features that make up ``feature`` (combined = the three parts)."""
    return list(COMBINED_PARTS) if feature == "combined" else [feature]


def cache_path(
    cache_root: str | Path,
    feature: str,
    cache_key: str,
    device: str | None = None,
    w2v2_layer: int = 7,
    w2v2_window: float = W2V2_DEFAULT_WINDOW_S,
    w2v2_precision: str = "auto",
) -> Path:
    """On-disk cache file for one base feature. Public so train.py
    (--no-extract) and extract_features.py share the exact layout; ``device``
    is resolved (None -> auto) because the w2v2 tag depends on the dtype."""
    if not device:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tag = _W2V2_DTYPE_TAG[_w2v2_dtype(w2v2_precision, device)] if feature == "w2v2" else ""
    return _cache_path(cache_root, feature, cache_key, w2v2_layer, w2v2_window, tag)


def cache_key_for(
    dataset_name: str, max_samples: int | None = None, seed: int | None = None
) -> str:
    """Cache key shared by extract_features.py and train.py. The subsample
    seed joins the key when a cap is set, so different ``--seed`` subsets
    never read each other's cached features."""
    key = sanitize(dataset_name)
    if max_samples:
        key += f"_{max_samples}"
        if seed is not None:
            key += f"_s{seed}"
    return key


def extract(
    samples: list[dict],
    feature: str,
    cache_key: str,
    *,
    device: str | None = None,
    w2v2_layer: int = 7,
    w2v2_window: float = W2V2_DEFAULT_WINDOW_S,
    w2v2_precision: str = "auto",
    sr: int = 16000,
    cache_root: str | Path = ".",
    force: bool = False,
    name: str | None = None,
) -> np.ndarray:
    """Extract a ``(N, D)`` feature matrix for ``samples`` (list of sample
    dicts with a ``path`` key). Cached on disk; ``force`` recomputes.

    ``w2v2_window <= 0`` (default) embeds the whole utterance; ``> 0`` splits
    into windows of that length. ``w2v2_window`` / ``w2v2_precision`` only
    affect the ``w2v2`` (and ``combined``) feature; ``name`` appears in the
    progress log lines."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if feature == "combined":
        parts = [
            extract(
                samples, part, cache_key,
                device=device, w2v2_layer=w2v2_layer,
                w2v2_window=w2v2_window, w2v2_precision=w2v2_precision, sr=sr,
                cache_root=cache_root, force=force, name=name,
            )
            for part in COMBINED_PARTS
        ]
        return np.hstack(parts)

    if feature not in BASE_FEATURES:
        raise ValueError(f"unknown feature: {feature!r}")

    cache_root = Path(cache_root)
    tag = _W2V2_DTYPE_TAG[_w2v2_dtype(w2v2_precision, device)] if feature == "w2v2" else ""
    path = _cache_path(cache_root, feature, cache_key, w2v2_layer, w2v2_window, tag)
    if not force and path.exists():
        return np.load(path)

    feats = _compute_base(
        [s["path"] for s in samples], feature, device, w2v2_layer,
        w2v2_window, w2v2_precision, sr, label=name or "",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, feats)
    return feats
