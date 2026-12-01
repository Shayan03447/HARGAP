"""Leakage tests: subject/segment disjointness and exact-duplicate windows under P2.

Runs on the synthetic benchmark always, and on every real cache + P2 manifest
present on disk (skipped when the data has not been built).
"""

from pathlib import Path

import numpy as np
import pytest

from hargap.data.cache import WindowStore
from hargap.protocols.manifest import FoldManifest
from hargap.verify.leakage import fold_leakage, window_hashes

ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_p2_has_no_leakage(synthetic_store, synthetic_p2_manifests):
    hashes = window_hashes(synthetic_store.windows)
    for m in synthetic_p2_manifests:
        res = fold_leakage(m.train_indices, m.val_indices, m.test_indices, synthetic_store.metadata, hashes)
        assert all(v == 0 for v in res.values()), (m.fold_id, res)


def test_duplicate_detector_catches_planted_duplicate(synthetic_store, synthetic_p2_manifests):
    m = synthetic_p2_manifests[0]
    windows = synthetic_store.windows.copy()
    windows[m.test_indices[0]] = windows[m.train_indices[0]]  # plant an exact copy
    res = fold_leakage(m.train_indices, m.val_indices, m.test_indices, synthetic_store.metadata, window_hashes(windows))
    assert res["exact_duplicate_test_windows"] == 1


@pytest.mark.parametrize("dataset", ["ucihar", "mhealth", "pamap2"])
def test_real_p2_manifests_have_no_leakage(dataset):
    cache = ROOT / "data" / "cache" / f"{dataset}_windows.npz"
    manifests = sorted((ROOT / "MANIFESTS").glob(f"{dataset}_p2_fold*_seed*.json"))
    if not cache.exists() or not manifests:
        pytest.skip(f"{dataset} cache/manifests not built")
    store = WindowStore.load(cache)
    hashes = window_hashes(store.windows)
    for mp in manifests:
        m = FoldManifest.load(mp)
        assert m.cache_sha256 == store.sha256, f"{mp.name} was built from a different cache"
        res = fold_leakage(m.train_indices, m.val_indices, m.test_indices, store.metadata, hashes)
        assert all(v == 0 for v in res.values()), (mp.name, res)
