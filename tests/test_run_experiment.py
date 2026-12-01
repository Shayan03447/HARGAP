"""End-to-end smoke test of scripts/run_experiment.py on a synthetic cache."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from hargap.data.cache import build_cache
from hargap.data.loaders import generate_synthetic_benchmark
from hargap.protocols.p2 import build_p2_folds

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_experiment.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("run_experiment", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_replicate_seeds_mapping():
    mod = _load_module()
    assert mod.replicate_seeds(1) == {"python": 1, "numpy": 11, "torch": 111}
    assert mod.replicate_seeds(2) != mod.replicate_seeds(1)


def test_matrix_smoke_writes_degeneracy_fields(tmp_path):
    windows, meta = generate_synthetic_benchmark(n_subjects=4, n_classes=3, n_channels=9,
                                                 windows_per_subject_class=10, seed=5)
    store = build_cache(windows, meta, tmp_path / "cache" / "synthetic_windows.npz")
    mdir = tmp_path / "manifests"
    for seed in (1, 2):
        for m in build_p2_folds(store.metadata, "synthetic", store.sha256, seed=seed)[:1]:
            m.save(mdir / f"synthetic_p2_fold{m.fold_id:02d}_seed{seed}")
    results = tmp_path / "runs.jsonl"
    cmd = [sys.executable, str(SCRIPT), "--matrix", "core", "--datasets", "synthetic",
           "--architectures", "cnn", "--protocols", "p2", "--mitigations", "baseline", "m1",
           "--smoke", "--allow-unverified", "--cpu", "--keep-going",
           "--manifests-dir", str(mdir), "--cache", str(tmp_path / "cache" / "synthetic_windows.npz"),
           "--results", str(results), "--checkpoints-dir", str(tmp_path / "ckpt"),
           "--state-file", str(tmp_path / "state.json")]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
    assert out.returncode == 0, out.stderr[-2000:]
    recs = [json.loads(l) for l in results.read_text().splitlines() if l.strip()]
    assert len(recs) == 4  # 2 seeds x 2 mitigations
    for r in recs:
        assert "n_predicted_classes" in r and "degenerate" in r
        assert r["train_seeds"]["torch"] == 100 * r["seed"] + 11
    m1 = [r for r in recs if r["mitigation"] == "m1"][0]
    scope = m1["mitigation_fit_scope"]["subject_normalizer"]
    assert scope["uses_labels"] is False
    # P2: the held-out and validation subjects are the only transductively fitted ones
    assert set(scope["eval_only_subjects_fitted_on_own_unlabelled_windows"]) >= set(map(int, [1]))
    # Resumable: a second invocation executes nothing new
    out2 = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
    assert '"executed": 0' in out2.stdout
