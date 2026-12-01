"""Campaign progress and compute-budget summary from RESULTS/runs.jsonl.

Tables for RQ1-RQ3 are produced by scripts/make_report_tables.py. This script
reports how much of the campaign has run, how much compute it used, and how
many runs are degenerate, so progress can be checked while runs are going.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hargap.eval.database import ResultDB  # noqa: E402
from hargap.report.tables import eligible_runs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="RESULTS/runs.jsonl")
    ap.add_argument("--failed", default="RESULTS/logs/failed_runs.jsonl")
    ap.add_argument("--out", default="RESULTS/campaign_progress.json")
    args = ap.parse_args()

    res = ROOT / args.results if not Path(args.results).is_absolute() else Path(args.results)
    raw = ResultDB(res).to_dataframe()
    df, counts = eligible_runs(raw) if not raw.empty else (raw, {"total_records": 0})
    out = {"results_path": str(res), "eligibility": counts}
    if not df.empty:
        secs = pd.to_numeric(df["wall_clock_sec"], errors="coerce").fillna(0)
        out["compute_hours_eligible_runs"] = float(secs.sum() / 3600.0)
        out["by_dataset"] = {}
        for d, g in df.groupby("dataset"):
            out["by_dataset"][d] = {
                "runs": int(len(g)),
                "degenerate": int(g["degenerate"].sum()),
                "hours": float(pd.to_numeric(g["wall_clock_sec"], errors="coerce").sum() / 3600.0),
                "mean_epochs": float(pd.to_numeric(g["total_epochs"], errors="coerce").mean()),
                "by_arch_mean_minutes": {a: float(pd.to_numeric(ga["wall_clock_sec"], errors="coerce").mean() / 60.0)
                                         for a, ga in g.groupby("architecture")},
            }
    failed = ROOT / args.failed if not Path(args.failed).is_absolute() else Path(args.failed)
    if failed.exists():
        recs = [json.loads(l) for l in failed.read_text(encoding="utf-8").splitlines() if l.strip()]
        done = set(df["run_id"]) if not df.empty else set()
        out["failed_attempts"] = len(recs)
        out["failed_not_yet_succeeded"] = sorted({r["run_id"] for r in recs} - done)
    p = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
