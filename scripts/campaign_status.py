"""Print campaign progress: completed / total runs per stage, failures, degenerate runs, ETA.

Usage (from the repository root):
    .venv\\Scripts\\python.exe scripts\\campaign_status.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    camp = _module("run_campaign")
    rx = _module("run_experiment")
    results = ROOT / "RESULTS" / "runs.jsonl"
    recs = {}
    if results.exists():
        for line in results.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["run_id"]] = r

    # Mean seconds per run for each (dataset, architecture), from completed runs
    secs = defaultdict(list)
    for r in recs.values():
        secs[(r["dataset"], r["architecture"])].append(r.get("budget", {}).get("wall_clock_seconds", 0.0))
    mean_secs = {k: sum(v) / len(v) for k, v in secs.items()}

    total = done = 0
    remaining_sec = 0.0
    unknown = 0
    print(f"{'stage':<6}{'block':<36}{'done':>6}{'total':>7}")
    for st in camp.STAGES:
        for block in camp.STAGES[st]:
            args = argparse.Namespace(manifests_dir="MANIFESTS", datasets=block["datasets"],
                                      architectures=block["architectures"], protocols=["p1", "p2"],
                                      mitigations=block["mitigations"], seeds=[1, 2, 3], cache=None,
                                      report=None, allow_unverified=False)
            ids = [c.run_id for c in rx._iter_matrix_runs(args)]
            n_done = sum(i in recs for i in ids)
            total += len(ids)
            done += n_done
            key = (block["datasets"][0], block["architectures"][0])
            if key in mean_secs:
                remaining_sec += mean_secs[key] * (len(ids) - n_done)
            else:
                unknown += len(ids) - n_done
            label = f"{block['datasets'][0]}/{block['architectures'][0]}/{block['mitigations'][0]}"
            print(f"{st:<6}{label:<36}{n_done:>6}{len(ids):>7}")

    degenerate = [i for i, r in recs.items() if r.get("degenerate")]
    failed_path = ROOT / "RESULTS" / "logs" / "failed_runs.jsonl"
    failed = set()
    if failed_path.exists():
        failed = {json.loads(l)["run_id"] for l in failed_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    pid_file = ROOT / "RESULTS" / "logs" / "campaign.pid"
    running = False
    if pid_file.exists():
        pid = pid_file.read_text().strip()
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
        running = pid in out

    print()
    print(f"Completed: {done} / {total} runs ({100.0 * done / max(total, 1):.1f}%)")
    print(f"Degenerate runs: {len(degenerate)}" + (f"  -> {degenerate[:5]}" if degenerate else ""))
    print(f"Failed (not yet succeeded): {len(failed - set(recs))}")
    print(f"Campaign process running: {'yes' if running else 'NO'}")
    if remaining_sec:
        extra = f" (+{unknown} runs of architectures not timed yet)" if unknown else ""
        print(f"Rough time left for timed blocks: {remaining_sec / 3600:.1f} h{extra}")
    print(f"Checked at {time.strftime('%Y-%m-%d %H:%M:%S')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
