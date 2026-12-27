"""Data split and loaders used by the notebook.

NOTE: this is a reconstruction. The original helper module was not part of the
project archive. It rebuilds the split with the same seed and logic as the
notebook's Task 1 cell and uses the augmentation defined there. The outputs saved
in the notebook came from the original module, so a re-run may differ slightly.
"""
import numpy as np
import torch
from datasets import concatenate_datasets, load_dataset
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import transforms as T

SEED, N_CLASSES, PER_CLASS = 42, 10, 800
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

eval_tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])
train_tf = T.Compose([
    T.Resize((224, 224)),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(degrees=10),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])


def load_splits():
    """Return (train, val, test, class_names): 5,600 / 1,200 / 1,200 images."""
    parts = load_dataset("tanganke/stl10", split=["train", "test"])
    pooled = concatenate_datasets([parts[0], parts[1]])
    names = parts[0].features["label"].names
    labels = np.array(pooled["label"])
    rng = np.random.RandomState(SEED)
    sel = np.sort(np.concatenate([
        rng.choice(np.where(labels == c)[0], PER_CLASS, replace=False)
        for c in range(N_CLASSES)]))
    train_idx, tmp_idx = train_test_split(sel, test_size=0.30, stratify=labels[sel], random_state=SEED)
    val_idx, test_idx = train_test_split(tmp_idx, test_size=0.50, stratify=labels[tmp_idx], random_state=SEED)
    return pooled.select(train_idx), pooled.select(val_idx), pooled.select(test_idx), names


def make_loader(ds, train, batch_size=32):
    """Augment and shuffle (seeded) when train=True; deterministic otherwise."""
    tf = train_tf if train else eval_tf

    def collate(batch):
        x = torch.stack([tf(b["image"].convert("RGB")) for b in batch])
        y = torch.tensor([b["label"] for b in batch])
        return x, y

    gen = torch.Generator().manual_seed(SEED) if train else None
    return DataLoader(ds, batch_size=batch_size, shuffle=train, generator=gen, collate_fn=collate)
