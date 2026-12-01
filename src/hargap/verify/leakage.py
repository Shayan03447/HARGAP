"""Automated subject-wise leakage checks for fold manifests over a WindowStore."""

import hashlib
from typing import Any, Dict

import numpy as np
import pandas as pd


def window_hashes(windows: np.ndarray) -> np.ndarray:
    """SHA-1 of each window's float32 bytes (exact-duplicate detection)."""
    return np.array([hashlib.sha1(np.ascontiguousarray(w, dtype=np.float32).tobytes()).hexdigest() for w in windows])


def fold_leakage(train_idx, val_idx, test_idx, metadata: pd.DataFrame, hashes: np.ndarray, subject_wise: bool = True) -> Dict[str, Any]:
    """
    Returns leakage counters for one fold. For a subject-wise fold every counter
    must be zero: no shared indices, subjects, (subject, segment) pairs, or test
    windows whose exact bytes also occur in train/val.
    """
    tr, va, te = (np.asarray(x, dtype=np.int64) for x in (train_idx, val_idx, test_idx))
    fit = np.concatenate([tr, va])
    subj = metadata["subject_id"].values
    seg = metadata["segment_id"].values
    fit_pairs = set(zip(subj[fit].tolist(), seg[fit].tolist()))
    te_pairs = set(zip(subj[te].tolist(), seg[te].tolist()))
    out = {
        "index_overlap": int(len(np.intersect1d(fit, te))),
        "exact_duplicate_test_windows": int(np.isin(hashes[te], hashes[fit]).sum()),
    }
    if subject_wise:
        out["subject_overlap"] = int(len(set(subj[fit].tolist()) & set(subj[te].tolist())))
        out["segment_overlap"] = int(len(fit_pairs & te_pairs))
    return out
