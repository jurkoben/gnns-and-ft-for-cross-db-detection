"""
Load a fine-tuned Wav2Vec2 checkpoint saved with `torch.save(model.state_dict(), ...)`
(as produced by the fine-tuning script) and return a plain HuggingFace
`Wav2Vec2Model` ready to be used as a feature extractor.

The checkpoint is expected to contain keys prefixed with `wav2vec.` (the backbone)
plus `classifier.*` / `dropout.*` keys from the training head. The head keys are
discarded; the backbone is loaded strictly.
"""
import os
import torch
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor

DEFAULT_MODEL_NAME = "facebook/wav2vec2-large-xlsr-53"


def load_backbone_from_ckpt(ckpt_path, model_name=DEFAULT_MODEL_NAME,
                            device="cuda", verbose=False):
    """
    Build a *fresh* Wav2Vec2Model from `model_name` (this pulls config + tokenizer
    defaults) and overwrite its weights from the fine-tuned checkpoint.

    Returns:
      backbone : Wav2Vec2Model, eval mode, on `device`.
    """
    backbone = Wav2Vec2Model.from_pretrained(model_name)
    state = torch.load(ckpt_path, map_location="cpu")

    # --- NEW: unwrap the training-time wrapper dict if present ---
    # finetune.py saves {"model": ..., "optimizer": ..., "scheduler": ...,
    #                    "epoch": ..., "args": ..., "split": ...}.
    # Older checkpoints (and `torch.save(model.state_dict())` calls) have
    # the weights at the top level. Handle both.
    if "model" in state and isinstance(state["model"], dict):
        state = state["model"]

    # Strip the training-only head, keep only the `wav2vec.` subtree.
    backbone_state = {
        k.replace("wav2vec.", "", 1): v
        for k, v in state.items()
        if k.startswith("wav2vec.")
    }
    
    # Strip the training-only head, keep only the `wav2vec.` subtree.
    backbone_state = {
        k.replace("wav2vec.", "", 1): v
        for k, v in state.items()
        if k.startswith("wav2vec.")
    }
    if not backbone_state:
        raise RuntimeError(
            f"No 'wav2vec.' keys found in {ckpt_path}. "
            f"First keys: {list(state.keys())[:5]}"
        )

    missing, unexpected = backbone.load_state_dict(backbone_state, strict=False)
    if verbose:
        print(f"[load_backbone] loaded {len(backbone_state)} tensors")
        if missing:
            print(f"  missing ({len(missing)}): {missing[:5]} ...")
        if unexpected:
            print(f"  unexpected ({len(unexpected)}): {unexpected[:5]} ...")
    # Missing keys would indicate the checkpoint doesn't cover the whole backbone;
    # unexpected keys would indicate a naming mismatch. Both warrant a warning.
    if missing or unexpected:
        print(f"[load_backbone] WARNING: missing={len(missing)} "
              f"unexpected={len(unexpected)} — verify the checkpoint.")

    return backbone.to(device).eval()


def load_processor(ckpt_dir=None, model_name=DEFAULT_MODEL_NAME):
    """
    Prefer a processor saved next to the checkpoint (recommended: your fine-tuning
    script should call `processor.save_pretrained(os.path.join(OUT_DIR, 'processor'))`).
    Falls back to re-downloading from `model_name`.
    """
    if ckpt_dir is not None:
        local = os.path.join(ckpt_dir, "processor")
        if os.path.isdir(local):
            return Wav2Vec2FeatureExtractor.from_pretrained(local)
    return Wav2Vec2FeatureExtractor.from_pretrained(model_name)
