"""Generate dissertation tables (and figures) from RESULTS/runs.jsonl.

Every number written here is computed from runs.jsonl. Smoke runs, pre-fix
records and cells containing degenerate runs are excluded from inference and
listed explicitly (see hargap.report.tables).

Outputs (RESULTS/tables/):
  eligibility.json        record counts and exclusions
  coverage.csv            completed vs expected runs per cell
  cell_summary.csv        per-cell mean/SD over subjects (seed-averaged)
  degenerate_runs.csv     every degenerate eligible run with its reason
  rq1_gap.csv/.json       P1 vs P2 gap
  rq2_rankings.json       Friedman / Kendall's W per dataset
  rq3_mitigations.csv/.json and rq3_verdict.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hargap.eval.database import ResultDB  # noqa: E402
from hargap.report.tables import (  # noqa: E402
    EXPECTED_SEEDS,
    eligible_runs,
    generate_table_rq1_gap,
    generate_table_rq2_rankings,
    generate_table_rq3_mitigations,
    rq3_verdict,
    subject_scores,
)


def expected_subjects_from_manifests(mdir: Path) -> dict:
    out = {}
    for mp in sorted(mdir.glob("*_p2_fold*_seed1.json")):
        d = json.loads(mp.read_text(encoding="utf-8"))
        out.setdefault(d["dataset"], set()).update(int(s) for s in d["test_subjects"])
    return out


def coverage_table(df: pd.DataFrame, expected_subjects: dict) -> pd.DataFrame:
    rows = []
    if df.empty:
        return pd.DataFrame(rows)
    for (d, a, p, m), g in df.groupby(["dataset", "architecture", "protocol", "mitigation"]):
        n_subj = len(expected_subjects.get(d, []))
        expected = len(EXPECTED_SEEDS) * (n_subj if p == "p2" else 1)
        rows.append({"dataset": d, "architecture": a, "protocol": p, "mitigation": m,
                     "completed": int(len(g)), "expected": int(expected) if n_subj else None,
                     "degenerate": int(g["degenerate"].sum()),
                     "hours": float(pd.to_numeric(g["wall_clock_sec"], errors="coerce").sum() / 3600.0)})
    return pd.DataFrame(rows)


def cell_summary(df: pd.DataFrame, expected_subjects: dict) -> pd.DataFrame:
    rows = []
    if df.empty:
        return pd.DataFrame(rows)
    for (d, a, p, m), _ in df.groupby(["dataset", "architecture", "protocol", "mitigation"]):
        info = subject_scores(df, d, a, p, m, expected_subjects=expected_subjects)
        row = {"dataset": d, "architecture": a, "protocol": p, "mitigation": m, "status": info["status"],
               "n_runs": info["n_runs"], "n_degenerate": info["n_degenerate"]}
        if info["status"] == "ok":
            s = info["scores"]
            row.update({"n_subjects": info["n_subjects"], "mean_macro_f1": float(s.mean()),
                        "sd_over_subjects": float(s.std(ddof=1)) if len(s) > 1 else None,
                        "min_subject": float(s.min()), "max_subject": float(s.max()),
                        "between_seed_sd": info["between_seed_sd_of_mean"]})
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="RESULTS/runs.jsonl")
    ap.add_argument("--manifests-dir", default="MANIFESTS")
    ap.add_argument("--out-dir", default="RESULTS/tables")
    args = ap.parse_args()

    res_path = ROOT / args.results if not Path(args.results).is_absolute() else Path(args.results)
    out_dir = ROOT / args.out_dir if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    expected = expected_subjects_from_manifests(ROOT / args.manifests_dir)

    raw = ResultDB(res_path).to_dataframe()
    if raw.empty:
        print(json.dumps({"status": "empty", "results": str(res_path)}))
        return 0
    df, counts = eligible_runs(raw)
    counts["results_path"] = str(res_path)
    counts["expected_subjects"] = {k: sorted(v) for k, v in expected.items()}
    counts["git_commits"] = sorted(df["git_commit"].dropna().unique().tolist()) if not df.empty else []
    (out_dir / "eligibility.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")

    coverage_table(df, expected).to_csv(out_dir / "coverage.csv", index=False)
    cell_summary(df, expected).to_csv(out_dir / "cell_summary.csv", index=False)

    # Degenerate runs with reasons, from the raw records
    recs = {r["run_id"]: r for r in ResultDB(res_path).load_all()}
    deg = []
    for rid in df.loc[df["degenerate"], "run_id"]:
        r = recs[rid]
        dg = r.get("degeneracy", {})
        deg.append({"run_id": rid, "macro_f1": r["metrics"]["macro_f1"], "n_predicted_classes": r.get("n_predicted_classes"),
                    "top_predicted_share": dg.get("top_predicted_share"), "reasons": ";".join(dg.get("degenerate_reasons", []))})
    pd.DataFrame(deg, columns=["run_id", "macro_f1", "n_predicted_classes", "top_predicted_share", "reasons"]).to_csv(
        out_dir / "degenerate_runs.csv", index=False)

    rq1 = generate_table_rq1_gap(df, expected_subjects=expected)
    rq1.to_csv(out_dir / "rq1_gap.csv", index=False)
    rq1.to_json(out_dir / "rq1_gap.json", orient="records", indent=2)

    rq2 = generate_table_rq2_rankings(df, expected_subjects=expected)
    (out_dir / "rq2_rankings.json").write_text(json.dumps(rq2, indent=2, default=str), encoding="utf-8")

    rq3 = generate_table_rq3_mitigations(df, expected_subjects=expected)
    rq3.to_csv(out_dir / "rq3_mitigations.csv", index=False)
    rq3.to_json(out_dir / "rq3_mitigations.json", orient="records", indent=2, default_handler=str)
    verdict = rq3_verdict(rq3)
    (out_dir / "rq3_verdict.json").write_text(json.dumps(verdict, indent=2, default=str), encoding="utf-8")

    summary = {
        "eligibility": {k: v for k, v in counts.items() if k != "expected_subjects"},
        "rq1_answered_pairs": int((rq1["status"] == "answered").sum()) if not rq1.empty else 0,
        "rq1_total_pairs": int(len(rq1)),
        "rq2": {d: v.get("status") for d, v in rq2.items()},
        "rq3": {m: v.get("status") for m, v in verdict.items()} if isinstance(verdict, dict) and "status" not in verdict else verdict,
        "outputs": str(out_dir),
    }
    (ROOT / "RESULTS" / "analysis_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
