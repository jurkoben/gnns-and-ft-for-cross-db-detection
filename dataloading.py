"""
dataloading.py

Single source of truth for "which files belong to which dataset, with which
label, and which speaker".

Design:

    build_<dataset>()           -> SAMPLE dict:
                                    {name, samples, labels, groups}

    extract_emb(sample_dict,
                model, processor) -> EMBEDDING dict:
                                    {name, X, y, groups, files}

    extract_emb_all(sample_dicts,
                    model, processor) -> dict[name -> EMBEDDING dict]

    create_samples()            -> list[SAMPLE dict]   (fine-tuning API)
    create_all_samples()        -> list[SAMPLE dict]   (all 8 datasets)
    speaker_grouped_split(...)  -> (train_pairs, val_pairs)
    lodo_split(...)             -> (train_pairs, val_pairs, test_pairs)

The fine-tuner consumes `create_samples` + `speaker_grouped_split` + its own
DataLoader (raw audio for backprop). The downstream classifier consumes
`build_*` + `extract_emb_all` (feature matrices for sklearn/linear probe).
"""

import os
import random
from collections import defaultdict

import numpy as np
import torch
import librosa
from tqdm.auto import tqdm
from transformers import Wav2Vec2FeatureExtractor

SR = 16000
DEFAULT_MODEL_NAME = "facebook/wav2vec2-large-xlsr-53"

KLEMPIR_DATASETS = "../datasets/"
DATASETS_ROOT    = "../datasets/"


# ===========================================================================
# 1. Internal helpers
# ===========================================================================

def _sample_dict(name, samples, labels, groups):
    assert len(samples) == len(labels) == len(groups), (
        f"{name}: samples={len(samples)} labels={len(labels)} "
        f"groups={len(groups)}")
    return {"name": name, "samples": samples, "labels": labels, "groups": groups}


def _list_wavs_recursive(base):
    out = []
    for root, _dirs, files in os.walk(base):
        for f in sorted(files):
            if f.lower().endswith(".wav"):
                out.append(os.path.join(root, f))
    return out


# ===========================================================================
# 2. build_<dataset>() — sample-list API
# ===========================================================================

def build_biosigchall(path=None, selector="a"):
    base = path or os.path.join(KLEMPIR_DATASETS, "BiosigChall2018")
    samples, labels, groups = [], [], []
    for fname in sorted(os.listdir(base)):
        if not (fname.endswith(f"{selector}.wav")
                or fname.endswith(f"{selector}.WAV")):
            continue
        if fname.startswith("PN"):
            label = 1
        elif fname.startswith("HC"):
            label = 0
        else:
            continue
        samples.append(os.path.join(base, fname))
        labels.append(label)
        # PN01_a.wav -> PN01
        groups.append(os.path.splitext(fname)[0].split("_")[0])
    return _sample_dict("biosigchall2018", samples, labels, groups)


def build_mvdr(path=None):
    base = path or os.path.join(KLEMPIR_DATASETS, "kcl")
    samples, labels, groups = [], [], []
    for fname in sorted(os.listdir(base)):
        if not fname.lower().endswith(".wav"):
            continue
        tag = fname[5:7]
        if tag == "hc":
            label = 0
        elif tag == "pd":
            label = 1
        else:
            continue
        samples.append(os.path.join(base, fname))
        labels.append(label)
        # ID00_hc_0_0_0.wav -> ID00
        groups.append(fname.split("_")[0])
    return _sample_dict("mvdr-kcl", samples, labels, groups)


def build_torgo(path=None, raise_on_unknown=True):
    base = path or os.path.join(KLEMPIR_DATASETS, "torgo_files")
    samples, labels, groups = [], [], []
    for fname in sorted(os.listdir(base)):
        if not fname.lower().endswith(".wav"):
            continue
        subj = fname.split("_")[0]
        # Healthy controls: FC*, MC*  |  Dysarthria: F*, M*
        if subj.startswith(("FC", "MC")):
            label = 0
        elif subj.startswith(("F", "M")):
            label = 1
        else:
            if raise_on_unknown:
                raise ValueError(f"Unknown TORGO subject in {fname!r}")
            continue
        samples.append(os.path.join(base, fname))
        labels.append(label)
        groups.append(subj)
    return _sample_dict("torgo", samples, labels, groups)


def build_uaspeech(path=None, max_per_subject=100):
    base = path or os.path.join(KLEMPIR_DATASETS, "uaspeech")
    samples, labels, groups = [], [], []
    for group_dir, label in (("noisereduced-uaspeech", 1),
                             ("noisereduced-uaspeech-control", 0)):
        gdir = os.path.join(base, group_dir)
        if not os.path.isdir(gdir):
            continue
        for subj in sorted(os.listdir(gdir)):
            sdir = os.path.join(gdir, subj)
            if not os.path.isdir(sdir):
                continue
            files = sorted(f for f in os.listdir(sdir)
                           if f.lower().endswith(".wav"))[:max_per_subject]
            for fname in files:
                samples.append(os.path.join(sdir, fname))
                labels.append(label)
                groups.append(subj)
    return _sample_dict("uaspeech", samples, labels, groups)


def build_italian(path=None, task_prefix="B1"):
    base = path or os.path.join(KLEMPIR_DATASETS,
                                "Parkinson_s voice and speech")
    samples, labels, groups = [], [], []
    for group_dir, label in (
        ("28 People with Parkinson_s disease", 1),
        ("22 Elderly Healthy Control",         0),
    ):
        gdir = os.path.join(base, group_dir)
        if not os.path.isdir(gdir):
            continue
        for root, _dirs, files in os.walk(gdir):
            # Speaker = the directory directly above the wav's parent for PD
            # (PD/grouptag/patient/*.wav), or the wav's parent for HC
            # (HC/patient/*.wav). Both cases: take the parent dir name; for
            # PD the parent dir IS the patient dir.
            speaker = os.path.basename(root)
            for fname in sorted(files):
                if not fname.lower().endswith(".wav"):
                    continue
                if not fname.startswith(task_prefix):
                    continue
                samples.append(os.path.join(root, fname))
                labels.append(label)
                groups.append(speaker)
    return _sample_dict("italian", samples, labels, groups)


def build_pc_gita_vowels(path=None, recording_selector="1"):
    base = path or os.path.join(KLEMPIR_DATASETS, "Vowels")
    samples, labels, groups = [], [], []
    for group, label in (("Control", 0), ("Patologicas", 1)):
        for vowel in ["A", "E", "I", "O", "U"]:
            d = os.path.join(base, group, vowel)
            if not os.path.isdir(d):
                continue
            for fname in sorted(os.listdir(d)):
                if not fname.lower().endswith(".wav"):
                    continue
                if not (fname.endswith(f"{recording_selector}.wav")
                        or fname.endswith(f"{recording_selector}.WAV")):
                    continue
                samples.append(os.path.join(d, fname))
                labels.append(label)
                groups.append(os.path.splitext(fname)[0])
    return _sample_dict("pc-gita vowels", samples, labels, groups)


def build_pc_gita_a_vowel(path=None, recording_selector="1"):
    base = path or os.path.join(KLEMPIR_DATASETS, "Vowels")
    samples, labels, groups = [], [], []
    for group, label in (("Control", 0), ("Patologicas", 1)):
        d = os.path.join(base, group, "A")
        if not os.path.isdir(d):
            continue
        for fname in sorted(os.listdir(d)):
            if not fname.lower().endswith(".wav"):
                continue
            if not (fname.endswith(f"{recording_selector}.wav")
                    or fname.endswith(f"{recording_selector}.WAV")):
                continue
            samples.append(os.path.join(d, fname))
            labels.append(label)
            groups.append(os.path.splitext(fname)[0])
    return _sample_dict("pc-gita a vowel", samples, labels, groups)


def _build_pc_gita_two_dir(name, hc_sub, pd_sub, input_dir):
    samples, labels, groups = [], [], []
    for sub, label in ((hc_sub, 0), (pd_sub, 1)):
        d = os.path.join(input_dir, sub)
        if not os.path.isdir(d):
            continue
        for fname in sorted(os.listdir(d)):
            if not fname.lower().endswith(".wav"):
                continue
            samples.append(os.path.join(d, fname))
            labels.append(label)
            groups.append(os.path.splitext(fname)[0])
    return _sample_dict(name, samples, labels, groups)


def build_pc_gita_read_text(
        path=None,
        input_dir=None):
    input_dir = input_dir or path or os.path.join(
        KLEMPIR_DATASETS, "read text",
        "ayerfuialmedico", "sin normalizar")
    return _build_pc_gita_two_dir("pc-gita read text", "hc", "pd", input_dir)


def build_pc_gita_monologue(
        path=None,
        input_dir=None):
    input_dir = input_dir or path or os.path.join(
        KLEMPIR_DATASETS, "monologue", "sin normalizar")
    return _build_pc_gita_two_dir("pc-gita monologue", "hc", "pd", input_dir)


def build_ewa_db(path=None, tasks=("phonation",)):
    base = path or os.path.join(DATASETS_ROOT, "EWA-DB")
    keep_all = not tasks
    samples, labels, groups = [], [], []
    for group_dir, label in (("Healthy", 0), ("Alzheimer", 1)):
        gdir = os.path.join(base, group_dir)
        if not os.path.isdir(gdir):
            continue
        for spk in sorted(os.listdir(gdir)):
            sdir = os.path.join(gdir, spk)
            if not os.path.isdir(sdir):
                continue
            avail = [t for t in os.listdir(sdir)
                     if os.path.isdir(os.path.join(sdir, t))]
            chosen = sorted(avail) if keep_all else [t for t in tasks if t in avail]
            for task in chosen:
                tdir = os.path.join(sdir, task)
                for fname in sorted(os.listdir(tdir)):
                    if not fname.lower().endswith(".wav"):
                        continue
                    samples.append(os.path.join(tdir, fname))
                    labels.append(label)
                    groups.append(spk)
    return _sample_dict("ewa-db", samples, labels, groups)


def build_alois_db(path=None, include_mci_non_eligible=False):
    base = path or os.path.join(DATASETS_ROOT, "ALOIS-DB")
    classes = [("HC", 0), ("MCI", 1)]
    if include_mci_non_eligible:
        classes.append(("MCI-non-eligible", 1))
    samples, labels, groups = [], [], []
    for sub, label in classes:
        d = os.path.join(base, sub)
        if not os.path.isdir(d):
            continue
        for fname in sorted(os.listdir(d)):
            if not fname.lower().endswith(".wav"):
                continue
            samples.append(os.path.join(d, fname))
            labels.append(label)
            groups.append(os.path.splitext(fname)[0])
    return _sample_dict("alois-db", samples, labels, groups)


# ===========================================================================
# 3. create_samples / create_all_samples
# ===========================================================================

def create_samples():
    """
    The dataset subset used for fine-tuning. Matches the previous
    `create_samples()` in splits.py: biosigchall2018, pc-gita vowels,
    pc-gita a-vowel, pc-gita read text, pc-gita monologue.
    """
    return [
        build_biosigchall(selector="a"),
        build_pc_gita_vowels(recording_selector="1"),
        build_pc_gita_a_vowel(recording_selector="1"),
        build_pc_gita_read_text(),
        build_pc_gita_monologue(),
    ]


def create_all_samples(uaspeech_max_per_subject=100,
                       italian_task_prefix="B1",
                       raise_on_unknown_torgo=True):
    """
    All datasets used for the downstream classifier / LODO. Excludes the
    'pc-gita a vowel' subset (duplicate of 'A' in 'pc-gita vowels') and
    ALOIS-DB (MCI vs HC is a different task than PD vs HC).

    NOTE: ALOIS-DB is intentionally NOT part of this list; this is why the
    rf-lodo sweep produces no `lodo-alois_db` fold. If you want it reported,
    evaluate it separately (its label semantics differ from PD-vs-HC).
    """
    return [
        build_biosigchall(selector="a"),
        build_pc_gita_vowels(recording_selector="1"),
        build_pc_gita_read_text(),
        build_pc_gita_monologue(),
        build_mvdr(),
        build_torgo(raise_on_unknown=raise_on_unknown_torgo),
        build_uaspeech(max_per_subject=uaspeech_max_per_subject),
        build_italian(task_prefix=italian_task_prefix),
        build_ewa_db(),
        build_alois_db(),
        #build_parkceleb(),
    ]


def build_parkceleb(path=None):
    base = path or os.path.join(DATASETS_ROOT, "PARKCELEB", "ParkCeleb")
    samples, labels, groups = [], [], []
    for group, label in (("PD", 1), ("CN", 0)):
        gdir = os.path.join(base, group)
        if not os.path.isdir(gdir):
            continue
        for path_ in _list_wavs_recursive(gdir):
            samples.append(path_)
            labels.append(label)
            # ParkCeleb: PD/pd_04/<video>/<video>.wav -> "pd_04"
            groups.append(os.path.basename(os.path.dirname(os.path.dirname(path_))))
    return _sample_dict("parkceleb", samples, labels, groups)


# ===========================================================================
# 4. Splitting (operates on lists of sample dicts)
# ===========================================================================

def _to_pairs(sample_dict):
    return list(zip(sample_dict["samples"], sample_dict["labels"]))


def speaker_grouped_split(datasets, val_ratio=0.2, seed=42):
    """Group-aware, class-stratified split. Same semantics as splits.py."""
    rng = random.Random(seed)
    train_samples, val_samples = [], []
    for ds in datasets:
        by_speaker = defaultdict(list)
        for path, label, sid in zip(ds["samples"], ds["labels"], ds["groups"]):
            by_speaker[sid].append((path, label))
        speakers = list(by_speaker.keys())
        rng.shuffle(speakers)
        pd_speakers = [s for s in speakers if by_speaker[s][0][1] == 1]
        hc_speakers = [s for s in speakers if by_speaker[s][0][1] == 0]

        def _split(lst):
            n_val = max(1, int(round(len(lst) * val_ratio)))
            return lst[n_val:], lst[:n_val]

        pd_train, pd_val = _split(pd_speakers)
        hc_train, hc_val = _split(hc_speakers)
        for s in pd_train + hc_train: train_samples.extend(by_speaker[s])
        for s in pd_val   + hc_val:   val_samples.extend(by_speaker[s])
    return train_samples, val_samples


# LEAKAGE FIX# -----------------------------------------------------------------
# Three-way speaker-grouped split. Previously, the 'held-out' fine-tune
# protocol selected its checkpoint on exactly the same speakers it later
# reported as "test" (via split_meta["val"]), which is model-selection
# leakage on the reported metric. We now carve the data into
# train / val / test *disjoint by speaker*:
#   train : used for gradient updates
#   val   : used ONLY for patience / best.pt selection
#   test  : never seen during fine-tuning; the only thing experiment.py reports
# This mirrors the LODO three-way fix, but per-dataset so the per-dataset
# test breakdown in experiment.py is preserved.
# ------------------------------------------------------------------------------
def speaker_grouped_split_three_way(datasets, val_ratio=0.2, test_ratio=0.2,
                                    seed=42):
    """
    Per-dataset three-way, class-stratified, speaker-grouped split.

    For each dataset:
      * speakers of each class are shuffled,
      * ceil(val_ratio * n) go to val,
      * ceil(test_ratio * n) go to test,
      * the rest to train.

    Datasets that don't have enough speakers of a class for all three
    buckets fall back to a two-way train/test split and contribute nothing
    to the global val bucket (a warning is emitted).

    Returns (train_pairs, val_pairs, test_pairs).
    """
    rng = random.Random(seed)
    train_samples, val_samples, test_samples = [], [], []

    for ds in datasets:
        by_speaker = defaultdict(list)
        for path, label, sid in zip(ds["samples"], ds["labels"], ds["groups"]):
            by_speaker[sid].append((path, label))

        speakers = list(by_speaker.keys())
        rng.shuffle(speakers)
        pd_speakers = [s for s in speakers if by_speaker[s][0][1] == 1]
        hc_speakers = [s for s in speakers if by_speaker[s][0][1] == 0]

        def _three_way(lst):
            n = len(lst)
            if n < 3:
                # Degenerate: two-way (val empty, test gets at least one).
                t = min(max(1, int(round(n * test_ratio))), n - 1)
                return lst[t:], [], lst[:t]
            n_val  = max(1, int(round(n * val_ratio)))
            n_test = max(1, int(round(n * test_ratio)))
            n_test = min(n_test, n - n_val - 1)
            n_val  = min(n_val,  n - n_test - 1)
            # Order returned: train, test, val  (callers unpack accordingly).
            return lst[n_val + n_test:], lst[n_val:n_val + n_test], lst[:n_val]

        pd_tr, pd_te, pd_va = _three_way(pd_speakers)
        hc_tr, hc_te, hc_va = _three_way(hc_speakers)

        if (not pd_va or not hc_va) and (pd_va or hc_va):
            print(f"[three_way] WARNING: {ds['name']} has too few speakers "
                  f"for a class-balanced val split; val will be empty for "
                  f"this dataset.")

        for s in pd_tr + hc_tr: train_samples.extend(by_speaker[s])
        for s in pd_va + hc_va: val_samples.extend(by_speaker[s])
        for s in pd_te + hc_te: test_samples.extend(by_speaker[s])

    return train_samples, val_samples, test_samples


def lodo_split(datasets, held_out, val_ratio=0.2, seed=42):
    # LODO FIX# ---------------------------------------------------------------
    # Previously the held-out dataset was used as the validation set during
    # fine-tuning, so `best.pt` was selected on the test set. Now the
    # supercorpus (all non-held-out datasets) is split into train/val by
    # speaker, and the held-out dataset is returned separately as `test`.
    # ------------------------------------------------------------------------
    train_super = [ds for ds in datasets if ds["name"] != held_out]
    held_out_ds = [ds for ds in datasets if ds["name"] == held_out]

    train, val = speaker_grouped_split(
        train_super, val_ratio=val_ratio, seed=seed)
    test = []
    for ds in held_out_ds:
        test.extend(_to_pairs(ds))
    return train, val, test


def lodo_samples(held_out="parkceleb", **kwargs):
    # LODO FIX# lodo_split now returns three lists; keep the public name
    # and return (train, test) for backwards compatibility with callers
    # that only care about the held-out set.
    train, _val, test = lodo_split(create_all_samples(**kwargs), held_out)
    return train, test


# ===========================================================================
# 5. Embedding API — operates on a sample dict, returns an embedding dict
# ===========================================================================
# NOTE: this section was accidentally omitted from the previous reference
# file. It is unchanged from the original and is required by experiment.py
# and experiment_baseline.py.

MAX_SECONDS = 360.0   # match dataset.py; clips longer than this are truncated

def extract_wav2vec_embedding_gpu(w2v2_model, audio, sr=SR, processor=None):
    if processor is None:
        processor = Wav2Vec2FeatureExtractor.from_pretrained(DEFAULT_MODEL_NAME)
    # OOM FIX# truncate to the same cap used by the fine-tuning DataLoader.
    max_len = int(sr * MAX_SECONDS)
    if len(audio) > max_len:
        audio = audio[:max_len]
    inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
    with torch.no_grad():
        # OOM FIX# last_hidden_state == hidden_states[-1]; no need for all.
        outputs = w2v2_model(inputs.input_values.to("cuda"))
        final = outputs.last_hidden_state                     # (B, T, H)
    pooled = final.mean(dim=1)                                # (B, H)
    arr = pooled.cpu().numpy()
    # SHAPE FIX# guarantee (H,) — one vector per clip — no matter B.
    assert arr.shape[0] == 1, f"expected B=1, got {arr.shape}"
    return arr[0]



def load_audio(path, sr=SR):
    audio, _ = librosa.load(path, sr=sr, mono=True)
    return audio

def extract_emb(sample_dict, wav2vec_model, processor, sr=SR):
    """
    Convert a sample dict (paths + labels + groups) into an embedding dict:
        {name, X (N,H), y (N,), groups (N,), files (list[str])}
    """
    name = sample_dict["name"]
    embeddings, labels, groups, files = [], [], [], []
    bar = tqdm(zip(sample_dict["samples"],
                   sample_dict["labels"],
                   sample_dict["groups"]),
               total=len(sample_dict["samples"]),
               desc=f"emb:{name}", unit="clip")
    for path, label, sid in bar:
        emb = extract_wav2vec_embedding_gpu(
            wav2vec_model, load_audio(path, sr=sr), sr=sr, processor=processor)
        # SHAPE FIX# per-clip contract is (H,). Enforce it here so a bad
        # extractor return can't silently poison the cache.
        assert emb.ndim == 1, f"{name}: per-clip emb has shape {emb.shape}"
        embeddings.append(emb)
        labels.append(label)
        groups.append(sid)
        files.append(path)

    # SHAPE FIX# stack explicitly — never rely on np.array's raggedness
    # heuristics. Empty dataset -> (0, H) is not knowable without H, so we
    # return an empty (0,) array and callers filter on len==0.
    if embeddings:
        X = np.stack(embeddings, axis=0)                       # (N, H)
        assert X.ndim == 2, f"{name}: X has shape {X.shape}"
    else:
        X = np.empty((0,), dtype=np.float32)

    return {
        "name":   name,
        "X":      X,
        "y":      np.array(labels),
        "groups": np.array(groups),
        "files":  files,
    }


def extract_emb_all(sample_dicts, wav2vec_model, processor, sr=SR):
    """Batch form: dict[name -> embedding dict]."""
    return {
        d["name"]: extract_emb(d, wav2vec_model, processor, sr=sr)
        for d in tqdm(sample_dicts, desc="extract_emb_all", unit="dataset")
    }


# Convenience alias — the old build_all_datasets-style entry point
def build_all_datasets(wav2vec_model, processor):
    return extract_emb_all(create_all_samples(), wav2vec_model, processor)
