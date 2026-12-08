"""Fixed train/validation/test split for the Bank Marketing task.

Created once in the Q1 notebook and saved to data/splits/bank_split.json.
Questions 2, 4 and 5 call `load_bank_split()` so that every model is trained,
tuned and evaluated on exactly the same rows.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import SEED, SPLITS_DIR
from data_utils import load_bank

SPLIT_FILE = SPLITS_DIR / "bank_split.json"


def make_split(y: pd.Series, seed: int = SEED, stratify: bool = True,
               test_size: float = 0.20, val_size: float = 0.20) -> dict[str, np.ndarray]:
    """60/20/20 split of row positions. Test is carved out first, then validation."""
    idx = np.arange(len(y))
    strat = y.values if stratify else None
    dev_idx, test_idx = train_test_split(idx, test_size=test_size, random_state=seed,
                                         stratify=strat)
    strat_dev = y.values[dev_idx] if stratify else None
    train_idx, val_idx = train_test_split(dev_idx, test_size=val_size / (1 - test_size),
                                          random_state=seed, stratify=strat_dev)
    return {"train": np.sort(train_idx), "val": np.sort(val_idx), "test": np.sort(test_idx)}


def save_split(split: dict[str, np.ndarray], meta: dict) -> None:
    payload = {k: v.tolist() for k, v in split.items()}
    payload["meta"] = meta
    SPLIT_FILE.write_text(json.dumps(payload), encoding="utf-8")


def load_bank_split():
    """Return (X_train, X_val, X_test, y_train, y_val, y_test); y is 1 for 'yes'."""
    df = load_bank()
    split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    X = df.drop(columns="y")
    y = (df["y"] == "yes").astype(int)
    parts = [split["train"], split["val"], split["test"]]
    # original row numbers are kept as the index so that rows can be traced back
    Xs = [X.iloc[p] for p in parts]
    ys = [y.iloc[p] for p in parts]
    return (*Xs, *ys)
