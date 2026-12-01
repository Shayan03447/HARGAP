"""Regression tests for the PAMAP2 degenerate-run bug (NaN dropouts reaching training)."""

import numpy as np
import pandas as pd
import pytest
import torch

from hargap.data.cache import WindowStore
from hargap.data.loaders import load_pamap2
from hargap.data.transform import interpolate_nan_within_activity
from hargap.eval.metrics import assess_degeneracy
from hargap.models.cnn import CNN1D
from hargap.train.trainer import NonFiniteError, train_fold


def _ts(n):
    return np.arange(n, dtype=np.float64) * 0.01


def test_interior_short_nan_run_is_linearly_filled():
    data = np.arange(10, dtype=np.float32).reshape(10, 1)
    data[3:6, 0] = np.nan
    labels = np.ones(10, dtype=int)
    repaired, keep, stats = interpolate_nan_within_activity(data, labels, _ts(10), max_gap_samples=5)
    assert keep.all()
    np.testing.assert_allclose(repaired[:, 0], np.arange(10, dtype=np.float32))
    assert stats["nan_values_filled"] == 3 and stats["rows_dropped"] == 0


def test_nan_never_interpolated_across_activity_change():
    # Label changes between rows 2 and 3. NaN sits at the end of activity 1 and
    # the start of activity 2; filling either would borrow values from the other
    # activity, so both rows must be dropped instead.
    data = np.array([[0.0], [1.0], [np.nan], [np.nan], [100.0], [101.0]], dtype=np.float32)
    labels = np.array([1, 1, 1, 2, 2, 2])
    repaired, keep, stats = interpolate_nan_within_activity(data, labels, _ts(6), max_gap_samples=10)
    assert keep.tolist() == [True, True, False, False, True, True]
    assert stats["nan_values_filled"] == 0
    assert stats["rows_dropped"] == 2


def test_nan_not_interpolated_across_timestamp_break():
    data = np.array([[0.0], [np.nan], [2.0]], dtype=np.float32)
    labels = np.ones(3, dtype=int)
    ts = np.array([0.0, 0.01, 5.0])  # long recording break before the last row
    _, keep, _ = interpolate_nan_within_activity(data, labels, ts, max_gap_samples=10)
    assert keep.tolist() == [True, False, True]


def test_long_nan_run_is_dropped_not_filled():
    data = np.ones((20, 2), dtype=np.float32)
    data[5:15, 1] = np.nan  # 10 missing samples, limit is 4
    labels = np.ones(20, dtype=int)
    repaired, keep, stats = interpolate_nan_within_activity(data, labels, _ts(20), max_gap_samples=4)
    assert (~keep).sum() == 10
    assert np.isfinite(repaired[keep]).all()


def test_window_store_rejects_nan():
    w = np.zeros((4, 3, 128), dtype=np.float32)
    w[2, 1, 7] = np.nan
    meta = pd.DataFrame({"subject_id": [1, 1, 2, 2], "activity_code": [0, 1, 0, 1]})
    with pytest.raises(ValueError, match="non-finite"):
        WindowStore(w, meta)


def test_window_store_load_rejects_nan_cache(tmp_path):
    w = np.zeros((2, 3, 128), dtype=np.float32)
    w[0, 0, 0] = np.inf
    np.savez_compressed(tmp_path / "bad.npz", windows=w)
    pd.DataFrame({"subject_id": [1, 2], "activity_code": [0, 1]}).to_parquet(tmp_path / "bad.parquet", index=False)
    with pytest.raises(ValueError, match="non-finite"):
        WindowStore.load(tmp_path / "bad.npz")


def test_trainer_refuses_nan_input():
    rng = np.random.RandomState(0)
    x = rng.randn(32, 3, 128).astype(np.float32)
    y = np.tile([0, 1], 16).astype(np.int64)
    x_bad = x.copy()
    x_bad[0, 0, 0] = np.nan
    with pytest.raises(NonFiniteError):
        train_fold(CNN1D(n_channels=3, n_classes=2), x_bad, y, x, y, x, y, n_classes=2, epochs_max=1, patience=1)


def test_degeneracy_flags_constant_prediction():
    y_true = np.repeat(np.arange(12), 10)
    res = assess_degeneracy(y_true, np.zeros_like(y_true), n_classes=12)
    assert res["degenerate"] and res["n_predicted_classes"] == 1
    ok = assess_degeneracy(y_true, y_true, n_classes=12)
    assert not ok["degenerate"] and ok["n_predicted_classes"] == 12


def _write_fake_pamap2(path, seed=0):
    """12 protocol activities x 1200 rows at 100 Hz with PAMAP2-style NaN dropouts."""
    rng = np.random.RandomState(seed)
    acts = [1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24]
    rows = []
    t = 0.0
    for a in acts:
        block = rng.randn(1200, 54).astype(np.float64) + a
        block[:, 0] = t + np.arange(1200) * 0.01
        block[:, 1] = a
        block[:, 2] = np.nan  # heart rate is mostly missing in PAMAP2
        rows.append(block)
        t = block[-1, 0] + 0.01
    arr = np.concatenate(rows)
    # Short dropouts on IMU columns, including one at an activity boundary
    for start in (100, 2500, 7000):
        arr[start:start + 7, 4:7] = np.nan
    arr[1195:1205, 21:24] = np.nan  # straddles activity 1 -> 2 boundary
    np.savetxt(path, arr, fmt="%.6f")


def test_load_pamap2_produces_finite_windows(tmp_path):
    _write_fake_pamap2(tmp_path / "subject101.dat")
    windows, meta, audit = load_pamap2(tmp_path, min_windows_per_activity=1)
    assert np.isfinite(windows).all()
    assert len(windows) == len(meta) > 0
    assert audit[101]["retained"]
    assert audit[101]["nan_stats"]["nan_values_filled"] > 0
    # Each window is labelled with a single activity code and came from one segment
    assert set(meta["activity_code"].unique()) == set(range(12))
