"""Run the official UCI-HAR split reproduction check (1D-CNN, seeded) and store the result.

Outputs RESULTS/validation/reproduction_ucihar_official_seed<seed>.json. The check compares
accuracy with the pre-registered comparability band (default 0.85-0.98). The result is
informative only if the model learned, so the record also carries the number of predicted
classes and the degeneracy flag from the trainer.

Training budget follows the original reproduction_check (up to 30 epochs, patience 10).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hargap.data.cache import WindowStore  # noqa: E402
from hargap.models.cnn import CNN1D  # noqa: E402
from hargap.protocols.manifest import FoldManifest  # noqa: E402
from hargap.train.trainer import set_seed, train_fold  # noqa: E402


def _run_experiment_module():
    spec = importlib.util.spec_from_file_location("run_experiment", ROOT / "scripts" / "run_experiment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--epochs-max", type=int, default=30)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--band", type=float, nargs=2, default=[0.85, 0.98])
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    rx = _run_experiment_module()
    store = WindowStore.load(ROOT / "data" / "cache" / "ucihar_windows.npz")
    m = FoldManifest.load(ROOT / "MANIFESTS" / "ucihar_official_fold00_seed1.json")
    tr_x, tr_y, tr_s = store.get_subset(np.array(m.train_indices))
    va_x, va_y, va_s = store.get_subset(np.array(m.val_indices))
    te_x, te_y, te_s = store.get_subset(np.array(m.test_indices))
    p_tr, p_va, p_te, _ = rx._build_mitigation("baseline", tr_x, tr_y, tr_s, va_x, va_s, te_x, te_s, seed=111)
    n_classes = int(store.metadata["activity_code"].nunique())
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    out_dir = ROOT / "RESULTS" / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in args.seeds:
        seeds = rx.replicate_seeds(s)
        set_seed(seeds["python"], seeds["numpy"], seeds["torch"])
        model = CNN1D(n_channels=store.n_channels, n_classes=n_classes)
        t0 = time.time()
        res = train_fold(model=model, train_x=p_tr, train_y=tr_y, val_x=p_va, val_y=va_y, test_x=p_te, test_y=te_y,
                         n_classes=n_classes, epochs_max=args.epochs_max, patience=args.patience, seeds=seeds,
                         device=device)
        acc, f1 = res["test_accuracy"], res["test_macro_f1"]
        learned = not res.get("degenerate", False)
        in_band = args.band[0] <= acc <= args.band[1]
        record = {
            "check": "official_split_reproduction",
            "seed": s, "train_seeds": seeds,
            "accuracy": acc, "macro_f1": f1,
            "n_predicted_classes": res.get("n_predicted_classes"), "degenerate": res.get("degenerate"),
            "expected_band": list(args.band), "in_band": bool(in_band),
            "status": ("WITHIN_BAND" if in_band else "OUTSIDE_BAND") if learned else "INVALID_MODEL_DID_NOT_LEARN",
            "epochs_max": args.epochs_max, "patience": args.patience, "total_epochs": res.get("total_epochs"),
            "test_subjects": m.test_subjects, "manifest_sha256": m.compute_sha256(), "cache_sha256": store.sha256,
            "wall_clock_seconds": round(time.time() - t0, 1),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        path = out_dir / f"reproduction_ucihar_official_seed{s}.json"
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(json.dumps(record, indent=2))
        print(f"Written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
