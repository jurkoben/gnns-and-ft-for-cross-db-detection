# dataset.py
import numpy as np
import torch
import torchaudio
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import Wav2Vec2FeatureExtractor

SAMPLE_RATE = 16000
MAX_SECONDS = 8.0


class DysarthricSpeechDataset(Dataset):
    """
    samples: list of (audio_path, label) tuples.
    label:   0 = healthy control, 1 = PD / dysarthric.
    """
    def __init__(self, samples, processor, max_seconds=MAX_SECONDS):
        self.samples = samples
        self.processor = processor
        self.max_len = int(SAMPLE_RATE * max_seconds)

    def __len__(self):
        return len(self.samples)

    def _load_audio(self, path):
        wav, sr = torchaudio.load(path)
        if wav.size(0) > 1:                                # downmix to mono
            wav = wav.mean(dim=0, keepdim=True)
        if sr != SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
        wav = wav.squeeze(0)                               # (T,)
        if wav.numel() > self.max_len:                     # truncate
            wav = wav[: self.max_len]
        else:                                              # right-pad
            wav = F.pad(wav, (0, self.max_len - wav.numel()))
        return wav

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        wav = self._load_audio(path)

        # processor returns normalized inputs (zero mean / unit var)
        inputs = self.processor(
            wav.numpy(),
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
        )
        return {
            "input_values":   inputs.input_values.squeeze(0),   # (T,)
            "attention_mask": inputs.attention_mask.squeeze(0), # (T,)
            "label":          torch.tensor(label, dtype=torch.long),
        }


def build_dataloaders(train_samples, val_samples, processor,
                      batch_size=4, num_workers=4):
    train_ds = DysarthricSpeechDataset(train_samples, processor)
    val_ds   = DysarthricSpeechDataset(val_samples,   processor)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, drop_last=False,
    )
    return train_loader, val_loader
