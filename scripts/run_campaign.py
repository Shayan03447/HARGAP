"""Full-budget campaign orchestrator (resumable).

Runs scripts/run_experiment.py --matrix core in the order required by the
supervisor's feedback, one (stage, dataset, architecture) block at a time so
that complete analysis cells appear early:

  a) UCI-HAR + MHEALTH baseline: CNN, CNN-LSTM, attention x {P1, P2} x seeds 1-3
  b) UCI-HAR + MHEALTH CNN mitigations M1, M2, M3 x {P1, P2} x seeds 1-3
  c) PAMAP2 (after the NaN fix): baseline for 4 architectures, CNN M1-M3
  d) UCI-HAR + MHEALTH baseline: LSTM (slowest architecture, run last so the
     other cells and RQ3 complete first)

Completed run_ids in RESULTS/runs.jsonl are skipped, so the script can be
stopped and restarted at any time. Failed runs are logged to
RESULTS/logs/failed_runs.jsonl and retried once at the end (--retry-passes).
Full budget always (epochs_max=150, patience=10); --smoke is not accepted.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ARCH_ORDER = ["cnn", "cnnlstm", "attn", "lstm"]  # fastest first

STAGES = {
    "a": [{"datasets": [d], "architectures": [a], "mitigations": ["baseline"]}
          for a in ARCH_ORDER if a != "lstm" for d in ("mhealth", "ucihar")],
    "b": [{"datasets": [d], "architectures": ["cnn"], "mitigations": [m]}
          for m in ("m1", "m2", "m3") for d in ("mhealth", "ucihar")],
    # PAMAP2 (4 retained subjects): baseline for all four architectures, and
    # M1-M3 on the CNN as for the other datasets.
    "c": ([{"datasets": ["pamap2"], "architectures": [a], "mitigations": ["baseline"]} for a in ARCH_ORDER]
          + [{"datasets": ["pamap2"], "architectures": ["cnn"], "mitigations": [m]} for m in ("m1", "m2", "m3")]),
    "d": [{"datasets": [d], "architectures": ["lstm"], "mitigations": ["baseline"]}
          for d in ("mhealth", "ucihar")],
}


def keep_awake() -> None:
    """Asks Windows not to sleep while this process runs (reverts automatically on exit)."""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def log(msg: str, path: Path) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_block(block: dict, args, log_path: Path) -> int:
    cmd = [sys.executable, str(ROOT / "scripts" / "run_experiment.py"), "--matrix", "core",
           "--datasets", *block["datasets"], "--architectures", *block["architectures"],
           "--mitigations", *block["mitigations"], "--protocols", "p1", "p2",
           "--seeds", "1", "2", "3", "--keep-going"]
    if args.cpu:
        cmd.append("--cpu")
    log(f"START block {block}", log_path)
    t0 = time.time()
    with open(ROOT / "RESULTS" / "logs" / "campaign_runs.log", "a", encoding="utf-8") as out:
        rc = subprocess.call(cmd, cwd=str(ROOT), stdout=out, stderr=subprocess.STDOUT)
    log(f"END block {block} rc={rc} minutes={(time.time() - t0) / 60:.1f}", log_path)
    return rc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="*", default=["a", "b", "c", "d"], choices=list(STAGES))
    ap.add_argument("--retry-passes", type=int, default=1)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    (ROOT / "RESULTS" / "logs").mkdir(parents=True, exist_ok=True)
    keep_awake()
    log_path = ROOT / "RESULTS" / "logs" / "campaign.log"
    import torch
    log(f"Campaign start: stages={args.stages} torch={torch.__version__} cuda={torch.cuda.is_available()} "
        f"device={'cpu (forced)' if args.cpu else (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')}",
        log_path)
    for p in range(1 + args.retry_passes):
        if p:
            log(f"Retry pass {p}: re-running blocks; completed runs are skipped", log_path)
        any_fail = False
        for st in args.stages:
            for block in STAGES[st]:
                if st == "c" and not (ROOT / "data" / "cache" / "pamap2_windows.npz").exists():
                    log("SKIP stage c: PAMAP2 cache not built", log_path)
                    break
                any_fail |= run_block(block, args, log_path) != 0
        if not any_fail:
            break
    log("Campaign finished", log_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
