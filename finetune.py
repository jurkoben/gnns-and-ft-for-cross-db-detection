"""
Fine-tune Wav2Vec2 on the combined dysarthria datasets.

Improvements over the prior version:
  * Differential backbone/head LR chosen by `FREEZE_N_LAYERS` (table below).
  * Optional linear LR decay across trainable encoder layers (LLRD), off by
    default — enable with `--llrd`.
  * Early stopping on the *evaluation* metric (default: auc_roc).
  * Class-weighted CE loss to fight imbalance (toggle `USE_CLASS_WEIGHTS`).
  * Mixed precision + GradScaler.
  * Gradient checkpointing on the backbone to allow larger batches.
  * Per-epoch metrics logged to CSV; best and last checkpoints both saved.
  * Full save/load (`optimizer`, `scheduler`, `epoch`) for resume.
  * Linear LR scaling with batch size (opt-in; see `_scale_lr`).
"""
import os
import csv
import time
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import (Wav2Vec2Model, Wav2Vec2FeatureExtractor,
                          get_cosine_schedule_with_warmup)
from tqdm import tqdm
from sklearn.metrics import roc_auc_score          # LODO FIX# AUC for patience

from dataset import build_dataloaders
import dataloading as data
import json


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL_NAME = "facebook/wav2vec2-large-xlsr-53"
OUT_DIR    = "checkpoints/wav2vec2_ce"

EPOCHS     = 15
PATIENCE   = 3
BATCH_SIZE = 12                  # raised from 4; scale LR accordingly

# (freeze_n -> backbone_lr, head_lr). Monotonically increasing with freeze_n.
LR_TABLE = {
    0:  (1e-6, 1e-3),            # full fine-tune: protect backbone
    8:  (3e-6, 5e-4),
    12: (5e-6, 5e-4),
    16: (1e-5, 1e-3),            # most frozen -> most LR headroom
}

WARMUP_STEPS = 200               # fixed steps, not ratio, for comparability
FREEZE_FEATURE_EXTRACTOR = True
USE_CLASS_WEIGHTS = True
USE_AMP           = True
USE_GRAD_CKPT     = True
GRAD_CLIP         = 1.0
SEED              = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class Wav2Vec2ForClassification(nn.Module):
    def __init__(self, model_name, num_labels=2, grad_ckpt=False):
        super().__init__()
        self.wav2vec = Wav2Vec2Model.from_pretrained(model_name)
        if grad_ckpt:
            self.wav2vec.gradient_checkpointing_enable()
        hidden = self.wav2vec.config.hidden_size
        self.classifier = nn.Linear(hidden, num_labels)
        self.dropout = nn.Dropout(0.1)
        self._frame_ratio = 1
        for s in self.wav2vec.config.conv_stride:
            self._frame_ratio *= s

    def forward(self, input_values, attention_mask=None):
        out = self.wav2vec(input_values, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        if attention_mask is not None:
            T = hidden.size(1); r = self._frame_ratio
            lengths = attention_mask.sum(-1)
            frame_lengths = torch.div(
                lengths + r - 1, r, rounding_mode="floor").clamp(max=T)
            idx = torch.arange(T, device=hidden.device).unsqueeze(0)
            mask = (idx < frame_lengths.unsqueeze(1)).unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
        else:
            pooled = hidden.mean(1)
        return self.classifier(self.dropout(pooled)), pooled


# FREEZE FIX# -----------------------------------------------------------------
# Previously only encoder.layers[:freeze_n] were frozen. feature_projection,
# encoder.layer_norm and encoder.pos_conv_embed stayed trainable, which is
# inconsistent when most of the encoder is frozen (they then absorb a
# disproportionate share of the gradient and effectively act as extra
# trainable capacity). Freeze them alongside when freeze_n > 0.
# ------------------------------------------------------------------------------
def freeze_layers(model, freeze_fe=True, freeze_n=0):
    if freeze_fe:
        model.wav2vec.feature_extractor._freeze_parameters()
    if freeze_n > 0:
        for p in model.wav2vec.encoder.layers[:freeze_n].parameters():
            p.requires_grad = False
        for module in (model.wav2vec.feature_projection,
                       model.wav2vec.encoder.layer_norm,
                       model.wav2vec.encoder.pos_conv_embed):
            for p in module.parameters():
                p.requires_grad = False


# ---------------------------------------------------------------------------
# Parameter groups (with optional layerwise LR decay)
# ---------------------------------------------------------------------------
def build_param_groups(model, backbone_lr, head_lr, llrd=0.9):
    head_params  = [p for n, p in model.named_parameters()
                    if p.requires_grad and not n.startswith("wav2vec")]
    groups = [{"params": head_params, "lr": head_lr, "name": "head"}]
    if not head_params:
        groups = []

    fe_params = [p for n, p in model.named_parameters()
                 if p.requires_grad and "wav2vec.feature_extractor" in n]
    if fe_params:
        groups.append({"params": fe_params, "lr": backbone_lr * 0.1,
                       "name": "feature_extractor"})

    encoder = model.wav2vec.encoder
    n_layers = len(encoder.layers)
    for i in range(n_layers - 1, -1, -1):
        layer_params = [p for p in encoder.layers[i].parameters()
                        if p.requires_grad]
        if not layer_params:
            continue
        if llrd is None:
            lr = backbone_lr
        else:
            depth = n_layers - i
            lr = backbone_lr * (llrd ** (depth - 1))
        groups.append({"params": layer_params, "lr": lr,
                       "name": f"encoder.layer.{i}"})

    used = {id(p) for g in groups for p in g["params"]}
    leftovers = [p for n, p in model.named_parameters()
                 if p.requires_grad and id(p) not in used]
    if leftovers:
        groups.append({"params": leftovers, "lr": backbone_lr,
                       "name": "backbone_other"})
    return groups


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(logits, labels):
    preds = logits.argmax(-1)
    n = labels.numel()
    tp = ((preds == 1) & (labels == 1)).sum().item()
    tn = ((preds == 0) & (labels == 0)).sum().item()
    fp = ((preds == 1) & (labels == 0)).sum().item()
    fn = ((preds == 0) & (labels == 1)).sum().item()
    acc = (tp + tn) / max(n, 1)
    prec = tp / max(tp + fp, 1)
    rec  = tp / max(tp + fn, 1)
    f1_macro_micro = (2 * prec * rec / max(prec + rec, 1e-9)) if (prec + rec) else 0.0
    rec_pos = tp / max(tp + fn, 1)
    rec_neg = tn / max(tn + fp, 1)
    bal_acc = 0.5 * (rec_pos + rec_neg)
    return {"accuracy": acc, "balanced_accuracy": bal_acc,
            "f1_micro": f1_macro_micro, "precision": prec, "recall": rec,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


# ---------------------------------------------------------------------------
# Eval pass
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, ce_loss):
    model.eval()
    total_loss = 0.0
    agg = {"tp": 0, "tn": 0, "fp": 0, "fn": 0, "n": 0}
    all_probs, all_trues = [], []
    for batch in loader:
        iv = batch["input_values"].to(DEVICE, non_blocking=True)
        am = batch["attention_mask"].to(DEVICE, non_blocking=True)
        lb = batch["label"].to(DEVICE, non_blocking=True)
        logits, _ = model(iv, am)
        total_loss += ce_loss(logits, lb).item() * lb.size(0)
        m = compute_metrics(logits, lb)
        for k in ("tp", "tn", "fp", "fn"):
            agg[k] += m[k]
        agg["n"] += lb.numel()
        # LODO FIX# collect probs for AUC (used as the patience metric)
        all_probs.append(torch.softmax(logits, dim=-1)[:, 1].cpu())
        all_trues.append(lb.cpu())
    n = agg["n"]
    tp, tn, fp, fn = agg["tp"], agg["tn"], agg["fp"], agg["fn"]
    acc = (tp + tn) / max(n, 1)
    rec_pos = tp / max(tp + fn, 1)
    rec_neg = tn / max(tn + fp, 1)
    bal_acc = 0.5 * (rec_pos + rec_neg)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * rec_pos / max(prec + rec_pos, 1e-9)
    # LODO FIX# binary AUC-ROC
    try:
        auc = float(roc_auc_score(torch.cat(all_trues).numpy(),
                                  torch.cat(all_probs).numpy()))
    except ValueError:
        auc = float("nan")
    return {"loss": total_loss / max(n, 1), "accuracy": acc,
            "balanced_accuracy": bal_acc, "f1_micro": f1,
            "precision": prec, "recall": rec_pos, "auc_roc": auc}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def _pick_lrs(freeze_n):
    if freeze_n in LR_TABLE:
        return LR_TABLE[freeze_n]
    nearest = min(LR_TABLE, key=lambda k: abs(k - freeze_n))
    return LR_TABLE[nearest]


def _scale_lr(bb_lr, head_lr, batch_size, base_bs=4):
    factor = batch_size / base_bs
    return bb_lr * factor, head_lr * factor


def make_held_out_split(datasets, val_ratio, seed):
    # LEAKAGE FIX# ------------------------------------------------------------
    # Previously two-way (train/val) and experiment.py reported the val set
    # as "test" — i.e. best.pt was selected on the same speakers it was
    # scored on. Now three-way: train / val (patience only) / test (reported).
    # ------------------------------------------------------------------------
    train, val, test = data.speaker_grouped_split_three_way(
        datasets, val_ratio=val_ratio, test_ratio=val_ratio, seed=seed)
    meta = {"protocol": "held-out", "val_ratio": val_ratio, "seed": seed,
            "train": {}, "val": {}, "test": {}}
    # Per-dataset file provenance, so experiment.py can reconstruct.
    for ds in datasets:
        tr = [p for p, _ in train if p.startswith(os.path.dirname(ds["samples"][0]))
              and p in set(ds["samples"])]
        va = [p for p, _ in val   if p in set(ds["samples"])]
        te = [p for p, _ in test  if p in set(ds["samples"])]
        meta["train"][ds["name"]] = tr
        meta["val"][ds["name"]]   = va
        meta["test"][ds["name"]]  = te
    return train, val, meta


def make_lodo_split(datasets, held_out, val_ratio, seed):
    # LODO FIX# ---------------------------------------------------------------
    # Three-way: train/val come from the non-held-out supercorpus; the
    # held-out dataset goes to `test` (never touched during fine-tuning).
    # ------------------------------------------------------------------------
    train, val, test = data.lodo_split(
        datasets, held_out, val_ratio=val_ratio, seed=seed)
    meta = {
        "protocol": "lodo",
        "held_out": held_out,
        "val_ratio": val_ratio,
        "seed": seed,
        # train/val = fine-tuning supercorpus; test = held-out dataset
        "train": {ds["name"]: [p for p in ds["samples"]
                               if p in set(pp for pp, _ in train)]
                  for ds in datasets if ds["name"] != held_out},
        "val":   {held_out: [p for p, _ in test]},
        "test":  {held_out: [p for p, _ in test]},
    }
    return train, val, meta


def run_all_lodo_folds(args):
    datasets = data.create_all_samples()
    for ds in datasets:
        run_name = f"lodo-{ds['name'].replace(' ', '_')}"
        run_dir = os.path.join(args.out_dir, run_name)

        if getattr(args, "skip_existing", False) and \
                os.path.isfile(os.path.join(run_dir, "best.pt")):
            print(f"[resume] {run_name} already has best.pt — skipping")
            continue

        args_ = argparse.Namespace(**vars(args))
        args_.held_out_dataset = ds["name"]
        args_.run_name = run_name
        print(f"[resume] running fold {ds['name']}")
        main_for_args(args_)


def main_for_args(args):
    # ---- 1. Build the split ----
    if args.split_protocol == "held-out":
        datasets = data.create_all_samples()
        train_samples, val_samples, split_meta = make_held_out_split(
            datasets, args.val_ratio, args.seed)
    elif args.split_protocol == "lodo":
        if not args.held_out_dataset:
            raise SystemExit("--held-out-dataset is required with "
                             "--split-protocol lodo")
        datasets = data.create_all_samples()
        train_samples, val_samples, split_meta = make_lodo_split(
            datasets, args.held_out_dataset, args.val_ratio, args.seed)
    else:
        raise ValueError(f"unknown split protocol: {args.split_protocol}")

    print(f"[split] protocol={split_meta['protocol']} "
          f"train={len(train_samples)} val={len(val_samples)}")

    # ---- 2. Per-run output dir ----
    run_dir = os.path.join(args.out_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)

    # ---- 3. Processor ----
    processor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)
    processor.save_pretrained(os.path.join(run_dir, "processor"))

    # ---- 4. Persist split ----
    with open(os.path.join(run_dir, "split.json"), "w") as f:
        json.dump(split_meta, f, indent=2)

    # ---- 5. Metrics CSV ----
    csv_path = os.path.join(run_dir, "metrics.csv")
    with open(csv_path, "w", newline="") as f:
        # LODO FIX# added val_auc
        csv.writer(f).writerow(["epoch", "train_loss", "val_loss",
                                "val_acc", "val_bal_acc", "val_f1",
                                "val_auc",
                                "val_precision", "val_recall",
                                "lr_head", "lr_backbone_top", "time_s"])

    # ---- 6. Seed ----
    set_seed(args.seed)

    # ---- 7. DataLoaders ----
    train_loader, val_loader = build_dataloaders(
        train_samples, val_samples, processor, batch_size=args.batch_size)

    # ---- 8. Model + LRs + optimizer + scheduler ----
    model = Wav2Vec2ForClassification(MODEL_NAME,
                                      grad_ckpt=USE_GRAD_CKPT).to(DEVICE)
    freeze_layers(model, FREEZE_FEATURE_EXTRACTOR, args.freeze_n)

    bb_lr, head_lr = _pick_lrs(args.freeze_n)
    if args.scale_lr:
        bb_lr, head_lr = _scale_lr(bb_lr, head_lr, args.batch_size)
    print(f"[config] freeze_n={args.freeze_n} batch={args.batch_size} "
          f"backbone_lr={bb_lr:.2e} head_lr={head_lr:.2e} llrd={args.llrd}")

    param_groups = build_param_groups(
        model, bb_lr, head_lr, llrd=0.9 if args.llrd else None)
    optimizer = AdamW(param_groups, weight_decay=0.01)

    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=min(WARMUP_STEPS, total_steps // 10),
        num_training_steps=total_steps)

    # ---- 9. Class-weighted CE ----
    if USE_CLASS_WEIGHTS:
        y = np.array([int(lb) for _, lb in train_samples])
        n_total = len(y)
        n_pos = max(int((y == 1).sum()), 1)
        n_neg = max(int((y == 0).sum()), 1)
        w = torch.tensor([n_total / (2 * n_neg), n_total / (2 * n_pos)],
                         dtype=torch.float, device=DEVICE)
        print(f"[config] class weights: HC={w[0].item():.3f} "
              f"PD={w[1].item():.3f}  (n_pos={n_pos}, n_neg={n_neg})")
    else:
        w = None
    ce_loss = nn.CrossEntropyLoss(weight=w)

    scaler = torch.cuda.amp.GradScaler(enabled=(USE_AMP and not args.no_amp))

    best_metric = -1.0
    epochs_since_best = 0

    # ---- 10. Training loop ----
    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        running = 0.0
        pbar = tqdm(train_loader, desc=f"[CE] epoch {epoch}")
        for batch in pbar:
            iv = batch["input_values"].to(DEVICE, non_blocking=True)
            am = batch["attention_mask"].to(DEVICE, non_blocking=True)
            lb = batch["label"].to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(USE_AMP and not args.no_amp)):
                logits, _ = model(iv, am)
                loss = ce_loss(logits, lb)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        val = evaluate(model, val_loader, ce_loss)
        lr_head = optimizer.param_groups[0]["lr"]
        lr_bb_top = next(
            (g["lr"] for g in optimizer.param_groups
             if g.get("name") ==
             f"encoder.layer.{len(model.wav2vec.encoder.layers) - 1}"),
            bb_lr)
        dt = time.time() - t0

        print(f"epoch {epoch}: train_loss={running/len(train_loader):.4f} "
              f"val_loss={val['loss']:.4f} val_acc={val['accuracy']:.4f} "
              f"val_bal_acc={val['balanced_accuracy']:.4f} "
              f"val_f1={val['f1_micro']:.4f} val_auc={val['auc_roc']:.4f} "
              f"({dt:.1f}s)")

        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, running/len(train_loader),
                                    val["loss"], val["accuracy"],
                                    val["balanced_accuracy"], val["f1_micro"],
                                    val["auc_roc"],
                                    val["precision"], val["recall"],
                                    lr_head, lr_bb_top, dt])

        # ---- checkpoint: last + best ----
        state = {
            "model":     model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch":     epoch,
            "args":      vars(args),
            "split":     split_meta,
        }
        torch.save(state, os.path.join(run_dir, "last.pt"))

        cur = val[args.metric]
        if cur > best_metric:
            best_metric = cur
            epochs_since_best = 0
            torch.save(state, os.path.join(run_dir, "best.pt"))
            print(f"  -> new best ({args.metric}={best_metric:.4f})")
        else:
            epochs_since_best += 1
            if epochs_since_best >= args.patience:
                print(f"Early stopping at epoch {epoch}: "
                      f"no improvement in {args.patience} epochs.")
                break

    print(f"Best {args.metric}: {best_metric:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze-n", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    # LODO FIX# default patience metric is now AUC-ROC (was balanced_accuracy)
    ap.add_argument("--metric", default="auc_roc",
                    choices=["accuracy", "balanced_accuracy", "f1_micro",
                             "auc_roc"])
    ap.add_argument("--llrd", action="store_true")
    ap.add_argument("--scale-lr", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--split-protocol", choices=["held-out", "lodo"],
                    default="held-out")
    ap.add_argument("--held-out-dataset", type=str, default=None)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--out-dir", type=str, default=OUT_DIR)
    ap.add_argument("--run-name", type=str, default="test")
    ap.add_argument("--all-lodo-folds", action="store_true",
                    help="Run one fine-tune per dataset; each writes to "
                         "<out-dir>/lodo-<dataset>/")
    ap.add_argument("--skip-existing", action="store_true",
                help="With --all-lodo-folds, skip folds whose run_dir "
                     "already contains best.pt (use to resume after a crash)")
    args = ap.parse_args()

    if args.all_lodo_folds:
        run_all_lodo_folds(args)
    else:
        main_for_args(args)

    print("Done.")


if __name__ == "__main__":
    main()
