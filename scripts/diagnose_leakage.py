"""Leakage diagnostics for subject-wise (P2) protocols.

Answers, with numbers, whether a high subject-wise score could come from
leakage rather than from genuine cross-subject generalisation:

1. Partition disjointness per P2 manifest: indices, subjects and
   (subject, segment) pairs never shared between train/val and test.
2. Exact duplicate windows: SHA-1 of every window's float32 bytes; counts of
   test windows whose exact bytes also occur in train/val.
3. Cache/metadata alignment (UCI-HAR): every cached window and its metadata
   row are compared against the raw release files row by row.
4. Nearest-neighbour distances (one fold): distance from each test window to
   its nearest training window, against the distance to the nearest
   NON-overlapping window of the same subject. Near-duplicate leakage would
   show test windows as close to training windows as to their own subject.

Writes RESULTS/diagnostics/leakage_<dataset>.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hargap.data.cache import WindowStore  # noqa: E402
from hargap.protocols.manifest import FoldManifest  # noqa: E402


def window_hashes(windows: np.ndarray) -> np.ndarray:
    return np.array([hashlib.sha1(np.ascontiguousarray(w).tobytes()).hexdigest() for w in windows])


def check_manifest(m: FoldManifest, meta, hashes) -> dict:
    tr, va, te = (np.asarray(x, dtype=np.int64) for x in (m.train_indices, m.val_indices, m.test_indices))
    fit = np.concatenate([tr, va])
    subj = meta["subject_id"].values
    seg = meta["segment_id"].values
    pairs = lambda idx: set(zip(subj[idx].tolist(), seg[idx].tolist()))  # noqa: E731
    test_hashes = hashes[te]
    dup_mask = np.isin(test_hashes, hashes[fit])
    return {
        "fold_id": int(m.fold_id),
        "seed": int(m.seed),
        "test_subjects": [int(s) for s in m.test_subjects],
        "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
        "index_overlap_fit_test": int(len(np.intersect1d(fit, te))),
        "subject_overlap_fit_test": sorted(set(map(int, subj[fit])) & set(map(int, subj[te]))),
        "manifest_subjects_match_metadata": sorted(set(map(int, subj[te]))) == sorted(map(int, m.test_subjects)),
        "segment_pair_overlap_fit_test": int(len(pairs(fit) & pairs(te))),
        "test_windows_with_exact_duplicate_in_fit": int(dup_mask.sum()),
    }


def ucihar_alignment(store: WindowStore, raw_dir: Path) -> dict:
    names = ["body_acc_x", "body_acc_y", "body_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z",
             "total_acc_x", "total_acc_y", "total_acc_z"]
    offset = 0
    mismatches = {"signal": 0, "subject": 0, "activity": 0}
    for split in ("train", "test"):
        subs = np.loadtxt(raw_dir / split / f"subject_{split}.txt", dtype=int)
        acts = np.loadtxt(raw_dir / split / f"y_{split}.txt", dtype=int) - 1
        n = len(subs)
        meta = store.metadata.iloc[offset:offset + n]
        mismatches["subject"] += int((meta["subject_id"].values != subs).sum())
        mismatches["activity"] += int((meta["activity_code"].values != acts).sum())
        for c, name in enumerate(names):
            raw = np.loadtxt(raw_dir / split / "Inertial Signals" / f"{name}_{split}.txt", dtype=np.float32)
            mismatches["signal"] += int((~np.all(store.windows[offset:offset + n, c, :] == raw, axis=1)).sum())
        offset += n
    return {"rows_checked": int(offset), "n_cache_windows": int(store.n_windows), "mismatching_rows": mismatches,
            "aligned": offset == store.n_windows and not any(mismatches.values())}


def nearest_neighbour(store: WindowStore, m: FoldManifest, overlap_exclusion: int = 1) -> dict:
    tr = np.asarray(m.train_indices)
    te = np.asarray(m.test_indices)
    x = store.windows
    mean = x[tr].mean(axis=(0, 2), keepdims=True)
    std = x[tr].std(axis=(0, 2), keepdims=True)
    z = ((x - mean) / np.where(std < 1e-8, 1, std)).reshape(len(x), -1).astype(np.float32)
    zt, ztr = z[te], z[tr]
    sq_t = (zt ** 2).sum(1)
    sq_tr = (ztr ** 2).sum(1)
    d_train = np.full(len(te), np.inf, dtype=np.float32)
    for i in range(0, len(ztr), 2048):
        block = sq_t[:, None] + sq_tr[None, i:i + 2048] - 2 * zt @ ztr[i:i + 2048].T
        d_train = np.minimum(d_train, block.min(1))
    d_train = np.sqrt(np.maximum(d_train, 0))
    # Same-subject distances, excluding the window itself and its overlapping neighbours
    dd = sq_t[:, None] + sq_t[None, :] - 2 * zt @ zt.T
    pos = np.arange(len(te))
    mask = np.abs(pos[:, None] - pos[None, :]) <= overlap_exclusion
    dd[mask] = np.inf
    d_self = np.sqrt(np.maximum(dd.min(1), 0))
    q = lambda a: {k: float(np.percentile(a, p)) for k, p in (("min", 0), ("p05", 5), ("median", 50), ("p95", 95))}  # noqa: E731
    return {
        "fold_id": int(m.fold_id), "test_subjects": [int(s) for s in m.test_subjects],
        "distance_space": "flattened windows, global z-score fitted on train",
        "test_to_nearest_train": q(d_train),
        "test_to_nearest_same_subject_non_overlapping": q(d_self),
        "fraction_test_closer_to_train_than_to_own_subject": float((d_train < d_self).mean()),
        "exact_zero_distance_to_train": int((d_train < 1e-6).sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--manifests-dir", default="MANIFESTS")
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--nn-fold", type=int, default=1, help="P2 fold for the nearest-neighbour analysis (0 = skip)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cache = Path(args.cache or ROOT / "data" / "cache" / f"{args.dataset}_windows.npz")
    store = WindowStore.load(cache)
    meta = store.metadata
    hashes = window_hashes(store.windows)
    uniq, counts = np.unique(hashes, return_counts=True)
    dup_hashes = set(uniq[counts > 1])
    cross_subject_dups = 0
    for h in dup_hashes:
        if meta["subject_id"].values[hashes == h].tolist().count(meta["subject_id"].values[hashes == h][0]) != (hashes == h).sum():
            cross_subject_dups += 1

    report = {
        "dataset": args.dataset,
        "cache": str(cache),
        "cache_sha256": store.sha256,
        "n_windows": int(store.n_windows),
        "exact_duplicates": {
            "distinct_windows": int(len(uniq)),
            "hashes_occurring_more_than_once": int(len(dup_hashes)),
            "duplicate_hashes_spanning_subjects": int(cross_subject_dups),
        },
        "p2_folds": [],
    }

    mdir = ROOT / args.manifests_dir
    for mp in sorted(mdir.glob(f"{args.dataset}_p2_fold*_seed1.json")):
        report["p2_folds"].append(check_manifest(FoldManifest.load(mp), meta, hashes))
    folds = report["p2_folds"]
    report["p2_summary"] = {
        "n_folds": len(folds),
        "all_index_disjoint": all(f["index_overlap_fit_test"] == 0 for f in folds),
        "all_subject_disjoint": all(not f["subject_overlap_fit_test"] for f in folds),
        "all_segment_disjoint": all(f["segment_pair_overlap_fit_test"] == 0 for f in folds),
        "total_test_windows_with_exact_duplicate_in_fit": int(sum(f["test_windows_with_exact_duplicate_in_fit"] for f in folds)),
        "manifest_subjects_match_metadata": all(f["manifest_subjects_match_metadata"] for f in folds),
    }

    if args.dataset == "ucihar":
        raw = Path(args.raw_dir or ROOT / "data" / "raw" / "ucihar")
        if raw.exists():
            report["cache_metadata_alignment"] = ucihar_alignment(store, raw)

    if args.nn_fold:
        mp = mdir / f"{args.dataset}_p2_fold{args.nn_fold:02d}_seed1.json"
        if mp.exists():
            report["nearest_neighbour"] = nearest_neighbour(store, FoldManifest.load(mp))

    out = Path(args.out or ROOT / "RESULTS" / "diagnostics" / f"leakage_{args.dataset}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "p2_folds"}
    print(json.dumps(summary, indent=2))
    print(f"Written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
