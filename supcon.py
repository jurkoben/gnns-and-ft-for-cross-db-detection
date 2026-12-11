"""
Supervised Contrastive Learning with Wav2Vec2 for audio classification.
This script implements a supervised contrastive learning framework using Wav2Vec2 as the backbone model
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor, get_cosine_schedule_with_warmup
from tqdm import tqdm

from dataset import build_dataloaders
import dataloading as data

# ---------------- config ----------------
MODEL_NAME = "facebook/wav2vec2-large-xlsr-53"
OUT_DIR = "checkpoints/wav2vec2_supcon"
EPOCHS = 15
BATCH_SIZE = 8                # SupCon benefits from larger batches (more positives/negatives)
LR_BACKBONE = 1e-5
LR_HEAD = 1e-3
WARMUP_RATIO = 0.1
TEMPERATURE = 0.07
LAMBDA_SUPCON = 1.0           # weight of SupCon term
LAMBDA_CE = 1.0               # weight of CE term (set 0.0 for pure SupCon)
FREEZE_FEATURE_EXTRACTOR = True
FREEZE_N_LAYERS = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ----------------------------------------


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss (Khosla et al., 2020).
    Expects L2-normalized features of shape (B, D) and integer labels (B,).
    """
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        device = features.device
        B = features.size(0)
        if B < 2:
            return torch.tensor(0.0, device=device, requires_grad=True)

        # similarity matrix
        sim = torch.matmul(features, features.T) / self.temperature  # (B, B)

        # mask self-similarity
        self_mask = torch.eye(B, dtype=torch.bool, device=device)
        sim = sim.masked_fill(self_mask, -1e9)

        # positive mask: same label, not self
        labels = labels.view(-1, 1)
        pos_mask = (labels == labels.T) & (~self_mask)

        # log-softmax over all non-self entries
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)

        # mean over positives per anchor
        pos_counts = pos_mask.sum(dim=1).clamp(min=1)
        loss = -(pos_mask.float() * log_prob).sum(dim=1) / pos_counts
        # Only average over anchors that have at least one positive
        valid = (pos_mask.sum(dim=1) > 0)
        if valid.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)
        return loss[valid].mean()

class Wav2Vec2SupCon(nn.Module):
    def __init__(self, model_name, num_labels=2, proj_dim=256):
        super().__init__()
        self.wav2vec = Wav2Vec2Model.from_pretrained(model_name)
        hidden = self.wav2vec.config.hidden_size

        # Projection head for contrastive space
        self.projection = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, proj_dim),
        )
        # Separate classifier on the pooled backbone representation
        self.classifier = nn.Linear(hidden, num_labels)
        self.dropout = nn.Dropout(0.1)

        # Precompute audio-samples-to-frames ratio of the CNN frontend
        self._frame_ratio = 1
        for s in self.wav2vec.config.conv_stride:
            self._frame_ratio *= s

    def forward(self, input_values, attention_mask=None):
        out = self.wav2vec(input_values, attention_mask=attention_mask)
        hidden = out.last_hidden_state                       # (B, T_frames, H)

        if attention_mask is not None:
            T_frames = hidden.size(1)
            ratio = self._frame_ratio
            lengths = attention_mask.sum(-1)                 # (B,) in audio samples
            frame_lengths = torch.div(
                lengths + ratio - 1, ratio, rounding_mode="floor"
            ).clamp(max=T_frames)

            idx = torch.arange(T_frames, device=hidden.device).unsqueeze(0)
            frame_mask = (idx < frame_lengths.unsqueeze(1)).unsqueeze(-1)  # (B, T, 1)
            frame_mask = frame_mask.to(hidden.dtype)

            pooled = (hidden * frame_mask).sum(1) / frame_mask.sum(1).clamp(min=1e-6)
        else:
            pooled = hidden.mean(1)

        proj = self.projection(pooled)
        proj = F.normalize(proj, dim=-1)
        logits = self.classifier(self.dropout(pooled))
        return proj, logits, pooled


def freeze_layers(model, freeze_fe=True, freeze_n=0):
    if freeze_fe:
        model.wav2vec.feature_extractor._freeze_parameters()
    if freeze_n > 0:
        for p in model.wav2vec.encoder.layers[:freeze_n].parameters():
            p.requires_grad = False


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    processor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)

    datasets = data.create_samples()
    train_samples, val_samples = data.speaker_grouped_split(
        datasets, val_ratio=0.2, seed=42
    )
    
    train_loader, val_loader = build_dataloaders(
        train_samples, val_samples, processor, batch_size=BATCH_SIZE
    )

    model = Wav2Vec2SupCon(MODEL_NAME).to(DEVICE)
    freeze_layers(model, FREEZE_FEATURE_EXTRACTOR, FREEZE_N_LAYERS)

    backbone_params = [p for n, p in model.named_parameters()
                       if p.requires_grad and n.startswith("wav2vec")]
    head_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and not n.startswith("wav2vec")]
    optimizer = AdamW([
        {"params": backbone_params, "lr": LR_BACKBONE},
        {"params": head_params,     "lr": LR_HEAD},
    ], weight_decay=0.01)

    total_steps = len(train_loader) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(total_steps * WARMUP_RATIO), total_steps
    )

    supcon_loss_fn = SupConLoss(temperature=TEMPERATURE)
    ce_loss_fn = nn.CrossEntropyLoss()

    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        model.train()
        running_sup = running_ce = 0.0
        for batch in tqdm(train_loader, desc=f"[SupCon] epoch {epoch}"):
            input_values = batch["input_values"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            proj, logits, _ = model(input_values, attention_mask)

            loss_sup = supcon_loss_fn(proj, labels)
            loss_ce = ce_loss_fn(logits, labels)
            loss = LAMBDA_SUPCON * loss_sup + LAMBDA_CE * loss_ce

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_sup += loss_sup.item()
            running_ce += loss_ce.item()

        # ---- validation (classification accuracy) ----
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for batch in val_loader:
                input_values = batch["input_values"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                labels = batch["label"].to(DEVICE)
                _, logits, _ = model(input_values, attention_mask)
                preds = logits.argmax(-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        val_acc = correct / max(total, 1)
        print(f"epoch {epoch}: sup={running_sup/len(train_loader):.4f} "
              f"ce={running_ce/len(train_loader):.4f} val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(OUT_DIR, "best.pt"))

    print(f"Best val acc: {best_val_acc:.4f}")

"""
Supervised Contrastive Learning with Wav2Vec2 for audio classification.
This script implements a supervised contrastive learning framework using Wav2Vec2 as the backbone model
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor, get_cosine_schedule_with_warmup
from tqdm import tqdm

from dataset import build_dataloaders
import dataloading as data

# ---------------- config ----------------
MODEL_NAME = "facebook/wav2vec2-large-xlsr-53"
OUT_DIR = "checkpoints/wav2vec2_supcon"
EPOCHS = 15
BATCH_SIZE = 8                # SupCon benefits from larger batches (more positives/negatives)
LR_BACKBONE = 1e-5
LR_HEAD = 1e-3
WARMUP_RATIO = 0.1
TEMPERATURE = 0.07
LAMBDA_SUPCON = 1.0           # weight of SupCon term
LAMBDA_CE = 1.0               # weight of CE term (set 0.0 for pure SupCon)
FREEZE_FEATURE_EXTRACTOR = True
FREEZE_N_LAYERS = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ----------------------------------------


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss (Khosla et al., 2020).
    Expects L2-normalized features of shape (B, D) and integer labels (B,).
    """
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        device = features.device
        B = features.size(0)
        if B < 2:
            return torch.tensor(0.0, device=device, requires_grad=True)

        # similarity matrix
        sim = torch.matmul(features, features.T) / self.temperature  # (B, B)

        # mask self-similarity
        self_mask = torch.eye(B, dtype=torch.bool, device=device)
        sim = sim.masked_fill(self_mask, -1e9)

        # positive mask: same label, not self
        labels = labels.view(-1, 1)
        pos_mask = (labels == labels.T) & (~self_mask)

        # log-softmax over all non-self entries
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)

        # mean over positives per anchor
        pos_counts = pos_mask.sum(dim=1).clamp(min=1)
        loss = -(pos_mask.float() * log_prob).sum(dim=1) / pos_counts
        # Only average over anchors that have at least one positive
        valid = (pos_mask.sum(dim=1) > 0)
        if valid.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)
        return loss[valid].mean()

class Wav2Vec2SupCon(nn.Module):
    def __init__(self, model_name, num_labels=2, proj_dim=256):
        super().__init__()
        self.wav2vec = Wav2Vec2Model.from_pretrained(model_name)
        hidden = self.wav2vec.config.hidden_size

        # Projection head for contrastive space
        self.projection = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, proj_dim),
        )
        # Separate classifier on the pooled backbone representation
        self.classifier = nn.Linear(hidden, num_labels)
        self.dropout = nn.Dropout(0.1)

        # Precompute audio-samples-to-frames ratio of the CNN frontend
        self._frame_ratio = 1
        for s in self.wav2vec.config.conv_stride:
            self._frame_ratio *= s

    def forward(self, input_values, attention_mask=None):
        out = self.wav2vec(input_values, attention_mask=attention_mask)
        hidden = out.last_hidden_state                       # (B, T_frames, H)

        if attention_mask is not None:
            T_frames = hidden.size(1)
            ratio = self._frame_ratio
            lengths = attention_mask.sum(-1)                 # (B,) in audio samples
            frame_lengths = torch.div(
                lengths + ratio - 1, ratio, rounding_mode="floor"
            ).clamp(max=T_frames)

            idx = torch.arange(T_frames, device=hidden.device).unsqueeze(0)
            frame_mask = (idx < frame_lengths.unsqueeze(1)).unsqueeze(-1)  # (B, T, 1)
            frame_mask = frame_mask.to(hidden.dtype)

            pooled = (hidden * frame_mask).sum(1) / frame_mask.sum(1).clamp(min=1e-6)
        else:
            pooled = hidden.mean(1)

        proj = self.projection(pooled)
        proj = F.normalize(proj, dim=-1)
        logits = self.classifier(self.dropout(pooled))
        return proj, logits, pooled


def freeze_layers(model, freeze_fe=True, freeze_n=0):
    if freeze_fe:
        model.wav2vec.feature_extractor._freeze_parameters()
    if freeze_n > 0:
        for p in model.wav2vec.encoder.layers[:freeze_n].parameters():
            p.requires_grad = False


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    processor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)

    datasets = data.create_samples()
    train_samples, val_samples = data.speaker_grouped_split(
        datasets, val_ratio=0.2, seed=42
    )
    
    train_loader, val_loader = build_dataloaders(
        train_samples, val_samples, processor, batch_size=BATCH_SIZE
    )

    model = Wav2Vec2SupCon(MODEL_NAME).to(DEVICE)
    freeze_layers(model, FREEZE_FEATURE_EXTRACTOR, FREEZE_N_LAYERS)

    backbone_params = [p for n, p in model.named_parameters()
                       if p.requires_grad and n.startswith("wav2vec")]
    head_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and not n.startswith("wav2vec")]
    optimizer = AdamW([
        {"params": backbone_params, "lr": LR_BACKBONE},
        {"params": head_params,     "lr": LR_HEAD},
    ], weight_decay=0.01)

    total_steps = len(train_loader) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(total_steps * WARMUP_RATIO), total_steps
    )

    supcon_loss_fn = SupConLoss(temperature=TEMPERATURE)
    ce_loss_fn = nn.CrossEntropyLoss()

    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        model.train()
        running_sup = running_ce = 0.0
        for batch in tqdm(train_loader, desc=f"[SupCon] epoch {epoch}"):
            input_values = batch["input_values"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            proj, logits, _ = model(input_values, attention_mask)

            loss_sup = supcon_loss_fn(proj, labels)
            loss_ce = ce_loss_fn(logits, labels)
            loss = LAMBDA_SUPCON * loss_sup + LAMBDA_CE * loss_ce

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_sup += loss_sup.item()
            running_ce += loss_ce.item()

        # ---- validation (classification accuracy) ----
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for batch in val_loader:
                input_values = batch["input_values"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                labels = batch["label"].to(DEVICE)
                _, logits, _ = model(input_values, attention_mask)
                preds = logits.argmax(-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        val_acc = correct / max(total, 1)
        print(f"epoch {epoch}: sup={running_sup/len(train_loader):.4f} "
              f"ce={running_ce/len(train_loader):.4f} val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(OUT_DIR, "best.pt"))

    print(f"Best val acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
