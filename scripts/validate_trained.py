"""Validation checks on properly trained models (full budget).

Subcommands
-----------
permutation  Label permutation test with positive control on one P2 fold.
             Both the true-label and the permuted model use the full training
             budget (epochs_max/patience from configs/base.yaml unless given).
probe        Closed-set identity probe on input windows (raw, baseline, M1),
             within-subject time-block split, full budget.
repprobe     Identity probe on penultimate features of TRAINED campaign
             checkpoints (e.g. baseline vs M1 CNN under P2), using the same
             fold-specific normalisation the model was trained with.

Outputs JSON under RESULTS/validation/.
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

from hargap.config import load_yaml  # noqa: E402
from hargap.data.cache import WindowStore  # noqa: E402
from hargap.models import build_model  # noqa: E402
from hargap.protocols.manifest import FoldManifest  # noqa: E402
from hargap.verify.checks import (  # noqa: E402
    extract_penultimate_features,
    identity_probe_check,
    permutation_check,
    representation_identity_probe,
)


def _run_experiment_module():
    spec = importlib.util.spec_from_file_location("run_experiment", ROOT / "scripts" / "run_experiment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _budget(args):
    base = load_yaml(ROOT / "configs" / "base.yaml") or {}
    tr = base.get("train", {})
    return int(args.epochs_max or tr.get("epochs_max", 150)), int(args.patience or tr.get("patience", 10))


def _device(args):
    return torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")


def _write(name: str, payload: dict) -> Path:
    out = ROOT / "RESULTS" / "validation" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    payload["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Written: {out}")
    return out


def cmd_permutation(args) -> int:
    rx = _run_experiment_module()
    store = WindowStore.load(ROOT / "data" / "cache" / f"{args.dataset}_windows.npz")
    m = FoldManifest.load(ROOT / "MANIFESTS" / f"{args.dataset}_p2_fold{args.fold:02d}_seed1.json")
    tr_x, tr_y, tr_s = store.get_subset(np.array(m.train_indices))
    va_x, va_y, va_s = store.get_subset(np.array(m.val_indices))
    te_x, te_y, te_s = store.get_subset(np.array(m.test_indices))
    p_tr, p_va, p_te, scope = rx._build_mitigation("baseline", tr_x, tr_y, tr_s, va_x, va_s, te_x, te_s, seed=111)
    n_classes = int(store.metadata["activity_code"].nunique())
    epochs_max, patience = _budget(args)
    n_ch = store.n_channels

    def factory():
        return build_model(args.arch, n_channels=n_ch, n_classes=n_classes)

    t0 = time.time()
    res = permutation_check(p_tr, tr_y, tr_s, p_va, va_y, p_te, te_y, n_classes=n_classes,
                            seed=args.seed, epochs_max=epochs_max, patience=patience,
                            model_factory=factory, device=_device(args),
                            val_subs=va_s, permute_val=args.permute_val)
    res.update({"dataset": args.dataset, "protocol": "p2", "fold_id": args.fold, "test_subjects": m.test_subjects,
                "architecture": args.arch, "normalisation": "baseline (global z-score, train only)",
                "seed": args.seed,
                "wall_clock_seconds": round(time.time() - t0, 1), "manifest_sha256": m.compute_sha256(),
                "cache_sha256": store.sha256})
    # The default seed keeps the original file name; other seeds get their own file.
    suffix = ("" if args.seed == 42 else f"_seed{args.seed}") + ("_permval" if args.permute_val else "")
    _write(f"permutation_{args.dataset}_fold{args.fold:02d}_{args.arch}{suffix}.json", res)
    return 0


def cmd_probe(args) -> int:
    store = WindowStore.load(ROOT / "data" / "cache" / f"{args.dataset}_windows.npz")
    meta = store.metadata
    order = meta["window_index"].values
    epochs_max, patience = _budget(args)
    t0 = time.time()
    res = identity_probe_check(store.windows, meta["subject_id"].values, meta["segment_id"].values, order,
                               variants=tuple(args.variants), gap_windows=args.gap, epochs_max=epochs_max,
                               patience=patience, seed=args.seed, device=_device(args))
    res.update({"dataset": args.dataset, "wall_clock_seconds": round(time.time() - t0, 1), "cache_sha256": store.sha256})
    _write(f"identity_probe_{args.dataset}.json", res)
    return 0


def cmd_repprobe(args) -> int:
    rx = _run_experiment_module()
    store = WindowStore.load(ROOT / "data" / "cache" / f"{args.dataset}_windows.npz")
    meta = store.metadata
    results = []
    for run_id in args.run_ids:
        ckpt_path = Path(args.ckpt_dir) / f"{run_id}.pt"
        if not ckpt_path.is_absolute():
            ckpt_path = ROOT / ckpt_path
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        proto = cfg["protocol"]
        mname = (f"{args.dataset}_p1_seed{proto['seed']}.json" if proto["kind"] == "p1"
                 else f"{args.dataset}_{proto['kind']}_fold{int(proto['fold_id']):02d}_seed{proto['seed']}.json")
        m = FoldManifest.load(ROOT / "MANIFESTS" / mname)
        if m.compute_sha256() != ckpt.get("manifest_sha256"):
            raise RuntimeError(f"{run_id}: manifest {mname} does not match the checkpoint's manifest hash")
        idx = {k: np.array(getattr(m, f"{k}_indices")) for k in ("train", "val", "test")}
        parts = {k: store.get_subset(v) for k, v in idx.items()}
        mit = cfg["mitigation"]["name"]
        p_tr, p_va, p_te, _ = rx._build_mitigation(
            mit, parts["train"][0], parts["train"][1], parts["train"][2], parts["val"][0], parts["val"][2],
            parts["test"][0], parts["test"][2], seed=cfg["seeds"]["torch"])
        if mit in ("m2", "m3"):
            # Probe features of un-augmented training windows, as at evaluation time.
            p_tr = rx._build_mitigation("m1" if mit == "m3" else "baseline", parts["train"][0], parts["train"][1],
                                        parts["train"][2], parts["val"][0], parts["val"][2], parts["test"][0],
                                        parts["test"][2], seed=cfg["seeds"]["torch"])[0]
        all_idx = np.concatenate([idx["train"], idx["val"], idx["test"]])
        x = np.concatenate([p_tr, p_va, p_te])
        model = build_model(cfg["model"]["name"], n_channels=store.n_channels, n_classes=cfg["model"]["n_classes"] or int(meta["activity_code"].nunique()))
        model.load_state_dict(ckpt["model_state_dict"])
        feats = extract_penultimate_features(model, x, device=torch.device("cpu"))
        res = representation_identity_probe(feats, meta["subject_id"].values[all_idx], meta["segment_id"].values[all_idx],
                                            meta["window_index"].values[all_idx], gap_windows=args.gap, seed=args.seed)
        res.update({"run_id": run_id, "mitigation": mit, "architecture": cfg["model"]["name"], "fold_id": m.fold_id,
                    "test_subjects": m.test_subjects})
        results.append(res)
    _write(f"representation_probe_{args.dataset}_{args.tag}.json", {"dataset": args.dataset, "runs": results})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("permutation", "probe", "repprobe"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", required=True)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--epochs-max", type=int, default=None)
        p.add_argument("--patience", type=int, default=None)
        p.add_argument("--cpu", action="store_true")
        p.add_argument("--gap", type=int, default=2)
        if name == "permutation":
            p.add_argument("--fold", type=int, default=1)
            p.add_argument("--arch", default="cnn")
            p.add_argument("--permute-val", action="store_true",
                           help="also shuffle validation labels within subjects in the permuted run")
        if name == "probe":
            p.add_argument("--variants", nargs="*", default=["raw", "baseline", "m1"])
        if name == "repprobe":
            p.add_argument("--run-ids", nargs="+", required=True)
            p.add_argument("--tag", default="trained")
            p.add_argument("--ckpt-dir", default="RESULTS/checkpoints")
    args = ap.parse_args()
    return {"permutation": cmd_permutation, "probe": cmd_probe, "repprobe": cmd_repprobe}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
