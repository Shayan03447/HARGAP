"""Design check: label permutation test with positive control (leakage sentinel)."""

import numpy as np
import torch
import torch.nn as nn

from hargap.data.loaders import generate_synthetic_benchmark
from hargap.verify.checks import (
    PERMUTATION_FAIL,
    PERMUTATION_INVALID,
    PERMUTATION_PASS,
    permutation_check,
)


def _split(seed=7, n_subjects=6, n_classes=4):
    windows, meta = generate_synthetic_benchmark(
        n_subjects=n_subjects, n_classes=n_classes, n_channels=6, windows_per_subject_class=12, seed=seed
    )
    subs = meta["subject_id"].values
    y = meta["activity_code"].values
    tr, va, te = np.isin(subs, [1, 2, 3, 4]), np.isin(subs, [5]), np.isin(subs, [6])
    return windows, y, subs, tr, va, te


def test_permutation_pass_requires_learning_positive_control():
    windows, y, subs, tr, va, te = _split()
    res = permutation_check(
        windows[tr], y[tr], subs[tr], windows[va], y[va], windows[te], y[te],
        n_classes=4, chance_margin=0.10, seed=42, epochs_max=25, patience=8,
    )
    assert res["positive_control"]["learned"], res["positive_control"]
    assert res["positive_control"]["test_macro_f1"] >= 0.25 + 0.10
    assert res["status"] == PERMUTATION_PASS, res
    assert res["passed"] is True


class _ConstantModel(nn.Module):
    """Ignores its input: can only learn a class prior, i.e. never learns the task."""

    def __init__(self, n_classes):
        super().__init__()
        self.fc = nn.Linear(1, n_classes)

    def forward(self, x):
        return self.fc(torch.zeros(x.shape[0], 1, device=x.device))


def test_degenerate_model_is_invalid_not_pass():
    # Previously a model that learned nothing scored below chance and "passed".
    windows, y, subs, tr, va, te = _split()
    res = permutation_check(
        windows[tr], y[tr], subs[tr], windows[va], y[va], windows[te], y[te],
        n_classes=4, seed=42, epochs_max=5, patience=3, model_factory=lambda: _ConstantModel(4),
    )
    assert res["permuted"]["at_or_below_chance"]  # the old test would have called this a pass
    assert res["status"] == PERMUTATION_INVALID
    assert res["passed"] is False


def test_subject_label_confound_is_detected_as_leakage():
    # Each subject performs a single activity and test windows come from training
    # subjects. Within-subject permutation cannot break the subject->label link,
    # so a model that recognises subjects still scores above chance: FAIL_LEAKAGE.
    windows, meta = generate_synthetic_benchmark(
        n_subjects=8, n_classes=4, n_channels=6, windows_per_subject_class=24, seed=3
    )
    subs = meta["subject_id"].values
    keep = meta["activity_code"].values == 0
    windows, subs = windows[keep], subs[keep]
    y = ((subs - 1) % 4).astype(np.int64)  # label is a function of subject
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(y))
    tr, va, te = idx[: int(0.6 * len(y))], idx[int(0.6 * len(y)): int(0.8 * len(y))], idx[int(0.8 * len(y)):]
    res = permutation_check(
        windows[tr], y[tr], subs[tr], windows[va], y[va], windows[te], y[te],
        n_classes=4, seed=42, epochs_max=25, patience=8,
    )
    assert res["positive_control"]["learned"]
    assert res["status"] == PERMUTATION_FAIL, res
