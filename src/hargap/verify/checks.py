"""Integrity checks: label permutation test, reproduction check, and identity probe.

Both validation checks are designed so that a model that has not learned cannot
"pass" them:

- The permutation test first trains a POSITIVE CONTROL on the true labels with
  the same data, model and budget. Only if that model is clearly above chance is
  the permuted-label result interpreted (status PASS / FAIL_LEAKAGE); otherwise
  the status is INVALID_MODEL_DID_NOT_LEARN.
- The identity probe is a CLOSED-SET subject classifier: every subject appears
  in probe-train, probe-val and probe-test, split by contiguous time blocks
  inside each recording segment with a gap of whole windows between blocks so
  that 50%-overlapping windows cannot straddle two partitions. (The previous
  design tested a closed-set classifier on subjects that never appeared in its
  training labels, so its accuracy was 0.0 by construction.)
"""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from hargap.eval.metrics import assess_degeneracy
from hargap.models.cnn import CNN1D
from hargap.models.probe import SubjectIdentityProbe
from hargap.train.trainer import set_seed, train_fold

PERMUTATION_PASS = "PASS"
PERMUTATION_FAIL = "FAIL_LEAKAGE"
PERMUTATION_INVALID = "INVALID_MODEL_DID_NOT_LEARN"


# ---------------------------------------------------------------------------
# Label permutation test with positive control
# ---------------------------------------------------------------------------

def permute_within_subjects(labels: np.ndarray, subjects: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    shuffled = np.asarray(labels).copy()
    for s in np.unique(subjects):
        mask = subjects == s
        shuffled[mask] = rng.permutation(shuffled[mask])
    return shuffled


def permutation_check(
    train_x: np.ndarray,
    train_y: np.ndarray,
    train_subs: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    n_classes: int,
    chance_margin: float = 0.02,
    positive_control_margin: float = 0.10,
    seed: int = 42,
    epochs_max: int = 150,
    patience: int = 10,
    model_factory: Optional[Callable[[], nn.Module]] = None,
    device: Optional[torch.device] = None,
    val_subs: Optional[np.ndarray] = None,
    permute_val: bool = False,
) -> Dict[str, Any]:
    """
    Label permutation test with a positive control.

    1. Positive control: train on TRUE labels. It must reach test macro-F1 >=
       1/K + positive_control_margin and be non-degenerate (>= 2 predicted
       classes, balanced accuracy above chance). Otherwise the pipeline cannot
       learn on this data/budget and the test is INVALID.
    2. Permuted run: identical model, data and budget, with training labels
       shuffled WITHIN each subject (activity signal severed, subject structure
       kept). Test macro-F1 must be <= 1/K + chance_margin, else FAIL_LEAKAGE.

    By default early stopping in the permuted run still uses the true validation
    labels, as in the real pipeline. Selecting the best epoch on true labels can
    lift a model that learned nothing above chance, so `permute_val=True` also
    shuffles the validation labels within each validation subject (`val_subs`
    required). The two variants are reported separately, never merged.
    """
    if model_factory is None:
        def model_factory():
            return CNN1D(n_channels=train_x.shape[1], n_classes=n_classes)

    chance = 1.0 / n_classes
    common = dict(
        val_x=val_x, val_y=val_y, test_x=test_x, test_y=test_y, n_classes=n_classes,
        epochs_max=epochs_max, patience=patience,
        seeds={"python": seed, "numpy": seed + 1, "torch": seed + 2}, device=device,
    )

    set_seed(seed, seed + 1, seed + 2)
    pos = train_fold(model=model_factory(), train_x=train_x, train_y=train_y, **common)
    pos_threshold = chance + positive_control_margin
    pos_learned = (pos["test_macro_f1"] >= pos_threshold) and not pos["degenerate"]

    # Default: only the training labels are permuted; early stopping still uses the
    # true validation labels, exactly as in the real pipeline. With permute_val the
    # validation labels are shuffled within subjects as well.
    shuffled_train_y = permute_within_subjects(train_y, train_subs, seed)
    perm_common = dict(common)
    if permute_val:
        if val_subs is None:
            raise ValueError("permute_val=True requires val_subs")
        perm_common["val_y"] = permute_within_subjects(val_y, val_subs, seed + 7)
    set_seed(seed, seed + 1, seed + 2)
    perm = train_fold(model=model_factory(), train_x=train_x, train_y=shuffled_train_y, **perm_common)
    perm_threshold = chance + chance_margin
    perm_at_chance = perm["test_macro_f1"] <= perm_threshold

    if not pos_learned:
        status = PERMUTATION_INVALID
    elif perm_at_chance:
        status = PERMUTATION_PASS
    else:
        status = PERMUTATION_FAIL

    return {
        "check": "permutation_test",
        "permute_val": bool(permute_val),
        "status": status,
        "passed": status == PERMUTATION_PASS,
        "chance_level": chance,
        "positive_control": {
            "test_macro_f1": float(pos["test_macro_f1"]),
            "test_balanced_accuracy": float(pos["test_balanced_accuracy"]),
            "threshold": pos_threshold,
            "learned": bool(pos_learned),
            "best_epoch": int(pos["best_epoch"]),
            "total_epochs": int(pos["total_epochs"]),
            "degeneracy": pos["degeneracy"],
        },
        "permuted": {
            "test_macro_f1": float(perm["test_macro_f1"]),
            "test_balanced_accuracy": float(perm["test_balanced_accuracy"]),
            "threshold": perm_threshold,
            "at_or_below_chance": bool(perm_at_chance),
            "best_epoch": int(perm["best_epoch"]),
            "total_epochs": int(perm["total_epochs"]),
            "degeneracy": perm["degeneracy"],
        },
        # Backward-compatible keys
        "test_macro_f1": float(perm["test_macro_f1"]),
        "threshold": perm_threshold,
        "margin": chance_margin,
        "positive_control_margin": positive_control_margin,
        "budget": {"epochs_max": epochs_max, "patience": patience},
    }


# ---------------------------------------------------------------------------
# Reproduction check (unchanged)
# ---------------------------------------------------------------------------

def reproduction_check(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    n_classes: int = 6,
    expected_band: Tuple[float, float] = (0.85, 0.98),
    seed: int = 1
) -> Dict[str, Any]:
    """
    Official UCI-HAR split reproduction check.
    Asserts that 1D-CNN achieves accuracy in the established published band [0.85, 0.98].
    """
    set_seed(seed, seed + 10, seed + 100)
    model = CNN1D(n_channels=train_x.shape[1], n_classes=n_classes)
    res = train_fold(
        model=model,
        train_x=train_x,
        train_y=train_y,
        val_x=val_x,
        val_y=val_y,
        test_x=test_x,
        test_y=test_y,
        n_classes=n_classes,
        epochs_max=30,
        patience=10,
        seeds={"python": seed, "numpy": seed + 10, "torch": seed + 100}
    )

    acc = res["test_accuracy"]
    f1 = res["test_macro_f1"]
    passed = (expected_band[0] <= acc <= expected_band[1])

    return {
        "check": "official_split_reproduction",
        "passed": passed,
        "accuracy": acc,
        "macro_f1": f1,
        "expected_band": list(expected_band),
    }


# ---------------------------------------------------------------------------
# Identity probe: closed-set, within-subject time-block split with gap
# ---------------------------------------------------------------------------

def time_block_split(
    subjects: np.ndarray,
    segment_ids: np.ndarray,
    order: np.ndarray,
    fractions: Sequence[float] = (0.6, 0.2, 0.2),
    gap_windows: int = 2,
    min_windows_per_block: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Splits windows into train/val/test by contiguous time blocks inside every
    (subject, segment) recording, leaving `gap_windows` windows unused between
    consecutive blocks.

    With 128-sample windows at stride 64, adjacent windows share 64 samples, so a
    gap of >= 1 window guarantees no sample is shared across partitions; the
    default of 2 adds margin. Because every segment is split, every subject (and
    every subject-activity pair long enough) appears in all three partitions,
    which is what a closed-set identity classifier requires.

    Segments too short to give each block `min_windows_per_block` windows after
    the gaps are left out entirely (returned in none of the partitions).
    """
    subjects = np.asarray(subjects)
    segment_ids = np.asarray(segment_ids)
    order = np.asarray(order)
    f_train, f_val, _ = fractions
    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    keys = np.stack([subjects, segment_ids], axis=1)
    for s, g in np.unique(keys, axis=0):
        idx = np.flatnonzero((subjects == s) & (segment_ids == g))
        idx = idx[np.argsort(order[idx], kind="stable")]
        usable = len(idx) - 2 * gap_windows
        if usable < 3 * min_windows_per_block:
            continue
        n_tr = max(min_windows_per_block, int(round(f_train * usable)))
        n_va = max(min_windows_per_block, int(round(f_val * usable)))
        n_te = usable - n_tr - n_va
        if n_te < min_windows_per_block:
            n_tr -= (min_windows_per_block - n_te)
            n_te = min_windows_per_block
        a = n_tr
        b = a + gap_windows
        c = b + n_va
        d = c + gap_windows
        train_idx.extend(idx[:a].tolist())
        val_idx.extend(idx[b:c].tolist())
        test_idx.extend(idx[d:d + n_te].tolist())

    return np.array(train_idx, dtype=np.int64), np.array(val_idx, dtype=np.int64), np.array(test_idx, dtype=np.int64)


def _zscore_global(train: np.ndarray, *others: np.ndarray, eps: float = 1e-8):
    mean = train.mean(axis=(0, 2), keepdims=True)
    std = train.std(axis=(0, 2), keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return [((a - mean) / std).astype(np.float32) for a in (train,) + others]


def _zscore_per_subject(train: np.ndarray, train_subs: np.ndarray, parts: List[Tuple[np.ndarray, np.ndarray]], eps: float = 1e-8):
    """M1-style per-subject z-score, statistics from each subject's probe-train windows."""
    stats = {}
    for s in np.unique(train_subs):
        w = train[train_subs == s]
        mean = w.mean(axis=(0, 2), keepdims=True)
        std = w.std(axis=(0, 2), keepdims=True)
        stats[int(s)] = (mean, np.where(std < eps, 1.0, std))
    out = []
    for x, subs in [(train, train_subs)] + parts:
        y = np.empty_like(x, dtype=np.float32)
        for s in np.unique(subs):
            m = subs == s
            mean, std = stats[int(s)]
            y[m] = (x[m] - mean) / std
        out.append(y)
    return out


def identity_probe_check(
    windows: np.ndarray,
    subjects: np.ndarray,
    segment_ids: np.ndarray,
    order: Optional[np.ndarray] = None,
    variants: Sequence[str] = ("raw", "baseline", "m1"),
    gap_windows: int = 2,
    epochs_max: int = 150,
    patience: int = 10,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Closed-set subject-identity probe on input windows.

    Quantifies how separable subjects are from their signals under each input
    treatment: "raw" (no normalisation), "baseline" (global z-score fitted on
    probe-train windows) and "m1" (per-subject z-score from each subject's
    probe-train windows). Reported against chance = 1 / n_subjects, not
    thresholded. A degenerate probe (fewer than two predicted subjects or not
    above chance) is marked INVALID rather than interpreted.
    """
    windows = np.asarray(windows, dtype=np.float32)
    subjects = np.asarray(subjects)
    order = np.arange(len(windows)) if order is None else np.asarray(order)
    tr, va, te = time_block_split(subjects, segment_ids, order, gap_windows=gap_windows)
    if len(tr) == 0 or len(va) == 0 or len(te) == 0:
        raise ValueError("Time-block split produced an empty partition; segments too short for the gap.")

    uniq = np.unique(subjects[tr])
    sub_map = {int(s): i for i, s in enumerate(uniq)}
    # Closed set: every subject must be present in all three partitions.
    missing = {
        name: sorted(set(map(int, uniq)) - set(map(int, np.unique(subjects[idx]))))
        for name, idx in (("val", va), ("test", te))
    }
    if any(missing.values()):
        raise ValueError(f"Closed-set probe requires every subject in every partition; missing: {missing}")

    def lab(idx):
        return np.array([sub_map[int(s)] for s in subjects[idx]], dtype=np.int64)

    y_tr, y_va, y_te = lab(tr), lab(va), lab(te)
    n_subj = len(uniq)
    chance = 1.0 / n_subj

    results: Dict[str, Any] = {}
    for variant in variants:
        x_tr, x_va, x_te = windows[tr], windows[va], windows[te]
        if variant == "baseline":
            x_tr, x_va, x_te = _zscore_global(x_tr, x_va, x_te)
        elif variant == "m1":
            x_tr, x_va, x_te = _zscore_per_subject(x_tr, subjects[tr], [(x_va, subjects[va]), (x_te, subjects[te])])
        elif variant != "raw":
            raise ValueError(f"Unknown probe variant {variant}")
        set_seed(seed, seed + 1, seed + 2)
        model = SubjectIdentityProbe(n_channels=windows.shape[1], n_subjects=n_subj)
        res = train_fold(
            model=model, train_x=x_tr, train_y=y_tr, val_x=x_va, val_y=y_va, test_x=x_te, test_y=y_te,
            n_classes=n_subj, epochs_max=epochs_max, patience=patience,
            seeds={"python": seed, "numpy": seed + 1, "torch": seed + 2}, device=device,
        )
        results[variant] = {
            "probe_accuracy": float(res["test_accuracy"]),
            "probe_macro_f1": float(res["test_macro_f1"]),
            "probe_balanced_accuracy": float(res["test_balanced_accuracy"]),
            "best_epoch": int(res["best_epoch"]),
            "total_epochs": int(res["total_epochs"]),
            "n_predicted_subjects": int(res["n_predicted_classes"]),
            "status": "INVALID_PROBE_DID_NOT_LEARN" if res["degenerate"] else "VALID",
        }

    return {
        "check": "identity_probe",
        "design": "closed_set_within_subject_time_blocks",
        "n_subjects": int(n_subj),
        "chance_accuracy": chance,
        "gap_windows": int(gap_windows),
        "split_sizes": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
        "variants": results,
        "budget": {"epochs_max": epochs_max, "patience": patience},
        "thresholded": False,
    }


# ---------------------------------------------------------------------------
# Identity probe on representations of a TRAINED HAR model
# ---------------------------------------------------------------------------

def extract_penultimate_features(model: nn.Module, x: np.ndarray, device: Optional[torch.device] = None, batch_size: int = 256) -> np.ndarray:
    """Returns the input to the model's final `fc` head (eval mode, no dropout)."""
    device = device or next(model.parameters()).device
    model = model.to(device).eval()
    captured: List[torch.Tensor] = []

    def hook(_module, inputs):
        captured.append(inputs[0].detach().cpu())

    handle = model.fc.register_forward_pre_hook(hook)
    try:
        with torch.no_grad():
            for i in range(0, len(x), batch_size):
                model(torch.from_numpy(np.ascontiguousarray(x[i:i + batch_size])).to(device))
    finally:
        handle.remove()
    return torch.cat(captured).numpy()


def _fit_predict_logistic(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, seed: int = 42,
                          l2: float = 1e-3, max_iter: int = 500) -> np.ndarray:
    """Multinomial logistic regression (standardised inputs, L2, full-batch L-BFGS) in torch."""
    classes = np.unique(y_tr)
    cmap = {c: i for i, c in enumerate(classes)}
    mean = x_tr.mean(axis=0, keepdims=True)
    std = x_tr.std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    xt = torch.tensor((x_tr - mean) / std, dtype=torch.float32)
    yt = torch.tensor([cmap[c] for c in y_tr], dtype=torch.long)
    torch.manual_seed(seed)
    lin = nn.Linear(xt.shape[1], len(classes))
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(lin(xt), yt) + l2 * (lin.weight ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        logits = lin(torch.tensor((x_te - mean) / std, dtype=torch.float32))
    return classes[logits.argmax(dim=1).numpy()]


def representation_identity_probe(
    features: np.ndarray,
    subjects: np.ndarray,
    segment_ids: np.ndarray,
    order: Optional[np.ndarray] = None,
    gap_windows: int = 2,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Closed-set linear (multinomial logistic regression) subject probe on frozen
    features of a trained HAR model, using the same time-block split. Measures
    how much subject identity the trained representation still carries.
    """
    from sklearn.metrics import accuracy_score, f1_score

    subjects = np.asarray(subjects)
    order = np.arange(len(features)) if order is None else np.asarray(order)
    tr, _va, te = time_block_split(subjects, segment_ids, order, gap_windows=gap_windows)
    pred = _fit_predict_logistic(features[tr], subjects[tr], features[te], seed=seed)
    n_subj = len(np.unique(subjects[tr]))
    deg = assess_degeneracy(subjects[te], pred, n_subj)
    return {
        "check": "representation_identity_probe",
        "probe": "logistic_regression_on_penultimate_features",
        "n_subjects": int(n_subj),
        "chance_accuracy": 1.0 / n_subj,
        "probe_accuracy": float(accuracy_score(subjects[te], pred)),
        "probe_macro_f1": float(f1_score(subjects[te], pred, average="macro", zero_division=0)),
        "n_predicted_subjects": int(deg["n_predicted_classes"]),
        "status": "INVALID_PROBE_DID_NOT_LEARN" if deg["degenerate"] else "VALID",
        "split_sizes": {"train": int(len(tr)), "test": int(len(te))},
    }
