"""Task 1.9 – shared PyTorch data loading (needs the `ml` extra). Reads only files of one stage directory."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


def left_pad(seqs, length: int, dtype="int64") -> np.ndarray:
    out = np.zeros((len(seqs), length), dtype)
    for r, s in enumerate(seqs):
        s = np.asarray(s)[-length:]
        if len(s):
            out[r, -len(s):] = s
    return out


class SeqTrainDataset(Dataset):
    """Next-item training pairs from seq_train: x = seq[:-1], y = seq[1:], mask = loss_mask[1:] (target is positive)."""

    def __init__(self, split_dir: Path, max_len: int):
        df = pd.read_parquet(Path(split_dir) / "seq_train.parquet")
        self.users = df.user_idx.to_numpy()
        self.x = left_pad([s[:-1] for s in df.item_seq], max_len)
        self.y = left_pad([s[1:] for s in df.item_seq], max_len)
        self.m = left_pad([s[1:] for s in df.loss_mask], max_len, "float32")
        self.r = left_pad([s[:-1] for s in df.rating_seq], max_len)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, i):
        return {"user": self.users[i], "x": self.x[i], "y": self.y[i], "mask": self.m[i], "rating": self.r[i]}


class SeqEvalDataset(Dataset):
    """Inference inputs from seq_eval (already left-padded to max_len)."""

    def __init__(self, split_dir: Path):
        df = pd.read_parquet(Path(split_dir) / "seq_eval.parquet")
        self.users = df.user_idx.to_numpy()
        self.x = np.stack(df.input_seq.to_numpy()).astype("int64") if len(df) else np.zeros((0, 1), "int64")
        self.r = np.stack(df.input_rating.to_numpy()).astype("int64") if len(df) else np.zeros((0, 1), "int64")
        self.length = df.input_len.to_numpy()

    def __len__(self):
        return len(self.users)

    def __getitem__(self, i):
        return {"user": self.users[i], "x": self.x[i], "rating": self.r[i], "len": self.length[i]}


class EdgeDataset(Dataset):
    """Positive user-item edges of the stage (graph_edges.parquet) with confidence weights."""

    def __init__(self, split_dir: Path):
        e = pd.read_parquet(Path(split_dir) / "graph_edges.parquet")
        self.u, self.i, self.w = e.user_idx.to_numpy("int64"), e.item_idx.to_numpy("int64"), e.w.to_numpy("float32")

    def __len__(self):
        return len(self.u)

    def __getitem__(self, k):
        return {"user": self.u[k], "item": self.i[k], "w": self.w[k]}


def make_loader(ds: Dataset, batch_size: int, shuffle: bool = True, seed: int = 2026, **kw) -> DataLoader:
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g, **kw)
