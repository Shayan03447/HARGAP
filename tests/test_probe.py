"""Design check: closed-set subject-identity probe with within-subject time-block split."""

import numpy as np
import pandas as pd
import pytest

from hargap.data.loaders import generate_synthetic_benchmark
from hargap.data.transform import window_segment
from hargap.verify.checks import identity_probe_check, representation_identity_probe, time_block_split


def _windowed_meta(n_subjects=4, n_segments=3, seg_len=128 * 12):
    """Metadata built by the real windowing code (start/end samples per window)."""
    rows = []
    for s in range(1, n_subjects + 1):
        for g in range(n_segments):
            _, metas = window_segment(np.zeros((seg_len, 2), dtype=np.float32), g, s, g, 128, 64)
            rows.extend(metas)
    return pd.DataFrame(rows)


def test_time_block_split_every_subject_in_every_partition_and_no_shared_samples():
    meta = _windowed_meta()
    subs, segs = meta["subject_id"].values, meta["segment_id"].values
    tr, va, te = time_block_split(subs, segs, meta["window_index"].values, gap_windows=1)
    assert len(set(tr) & set(va)) == 0 and len(set(tr) & set(te)) == 0 and len(set(va) & set(te)) == 0
    for part in (tr, va, te):
        assert set(subs[part]) == set(subs)
    # No raw sample may be shared between partitions inside a segment
    for (s, g), grp in meta.groupby(["subject_id", "segment_id"]):
        def samples(part):
            sel = grp.index.intersection(part)
            out = set()
            for i in sel:
                out.update(range(meta.at[i, "start_sample"], meta.at[i, "end_sample"]))
            return out
        a, b, c = samples(tr), samples(va), samples(te)
        assert not (a & b) and not (a & c) and not (b & c)
        assert max(a) < min(b) and max(b) < min(c)  # chronological blocks


def test_gap_zero_would_share_samples():
    # Sanity check of the test above: without a gap, adjacent 50%-overlap windows share samples.
    meta = _windowed_meta(n_subjects=1, n_segments=1)
    tr, va, _ = time_block_split(meta["subject_id"].values, meta["segment_id"].values,
                                 meta["window_index"].values, gap_windows=0)
    last_tr = meta.loc[tr, "end_sample"].max()
    first_va = meta.loc[va, "start_sample"].min()
    assert first_va < last_tr


def test_identity_probe_closed_set_above_chance_on_synthetic():
    windows, meta = generate_synthetic_benchmark(
        n_subjects=5, n_classes=3, n_channels=6, windows_per_subject_class=20, seed=13
    )
    res = identity_probe_check(
        windows, meta["subject_id"].values, meta["segment_id"].values, meta["window_index"].values,
        variants=("raw", "m1"), epochs_max=20, patience=6, seed=21,
    )
    assert res["design"] == "closed_set_within_subject_time_blocks"
    assert res["n_subjects"] == 5 and np.isclose(res["chance_accuracy"], 0.2)
    raw = res["variants"]["raw"]
    # Synthetic subjects have distinct gains/offsets: identity must be recoverable from raw signal.
    assert raw["status"] == "VALID"
    assert raw["probe_accuracy"] > res["chance_accuracy"] + 0.2
    assert "m1" in res["variants"]


def test_probe_rejects_open_set_split():
    windows, meta = generate_synthetic_benchmark(n_subjects=3, n_classes=2, n_channels=3,
                                                 windows_per_subject_class=3, seed=1)
    # 3 windows per segment cannot form three blocks plus gaps -> nothing to split
    with pytest.raises(ValueError):
        identity_probe_check(windows, meta["subject_id"].values, meta["segment_id"].values,
                             variants=("raw",), epochs_max=1, patience=1)


def test_representation_probe_on_features():
    rng = np.random.RandomState(0)
    subs = np.repeat([1, 2, 3], 60)
    segs = np.zeros_like(subs)
    feats = rng.randn(len(subs), 8) + subs[:, None] * 2.0
    res = representation_identity_probe(feats, subs, segs)
    assert res["status"] == "VALID" and res["probe_accuracy"] > 0.9
