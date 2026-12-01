"""Dissertation tables for RQ1-RQ3, built only from eligible runs in runs.jsonl.

Eligibility rules (applied before any statistic):
  * smoke runs (1 epoch) are excluded;
  * records written before degeneracy tracking (no `degenerate` field) are excluded;
  * a cell (dataset x architecture x protocol x mitigation) that contains ANY
    degenerate run is not analysed: it is reported with status
    "not_answered_degenerate_runs" instead of a statistic;
  * a cell must have every expected seed for every subject; incomplete cells are
    reported as "not_answered_incomplete_coverage".

Per-subject scores are the MEAN over seeds (never the maximum). Under P2 a
subject's score is its LOSO fold's macro-F1; under P1 it is the subject's
macro-F1 on the record-wise test windows.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from hargap.stats.mitigations import evaluate_mitigation_condition, evaluate_rq3_family, verify_rq3_affirmative
from hargap.stats.rankings import friedman_ranking_test
from hargap.stats.tests import holm_adjust_pvalues, paired_wilcoxon_test

EXPECTED_SEEDS = (1, 2, 3)


def eligible_runs(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Drops smoke runs and pre-fix records; returns the filtered frame and counts."""
    counts = {"total_records": int(len(df))}
    if df.empty:
        return df, counts
    smoke = df["smoke"].fillna(False).astype(bool) if "smoke" in df else pd.Series(False, index=df.index)
    no_flag = df["degenerate"].isna() if "degenerate" in df else pd.Series(True, index=df.index)
    counts["excluded_smoke"] = int(smoke.sum())
    counts["excluded_no_degeneracy_flag"] = int((~smoke & no_flag).sum())
    out = df[~smoke & ~no_flag].copy()
    out["degenerate"] = out["degenerate"].astype(bool)
    # If a run_id was recorded more than once (e.g. a retried run), keep the last record.
    out = out.drop_duplicates(subset="run_id", keep="last")
    counts["eligible"] = int(len(out))
    counts["eligible_degenerate"] = int(out["degenerate"].sum())
    return out, counts


def subject_scores(
    df: pd.DataFrame, dataset: str, architecture: str, protocol: str, mitigation: str,
    expected_seeds=EXPECTED_SEEDS, expected_subjects: Optional[Dict[str, set]] = None,
) -> Dict[str, Any]:
    """
    Per-subject macro-F1 averaged over seeds for one cell, with a status:
    ok | no_runs | not_answered_degenerate_runs | not_answered_incomplete_coverage.
    """
    cell = df[(df["dataset"] == dataset) & (df["architecture"] == architecture)
              & (df["protocol"] == protocol) & (df["mitigation"] == mitigation)]
    info: Dict[str, Any] = {"n_runs": int(len(cell)), "n_degenerate": int(cell["degenerate"].sum()) if len(cell) else 0}
    if cell.empty:
        info["status"] = "no_runs"
        return info
    if info["n_degenerate"] > 0:
        info["status"] = "not_answered_degenerate_runs"
        info["degenerate_run_ids"] = cell.loc[cell["degenerate"], "run_id"].tolist()
        return info
    sub_cols = [c for c in cell.columns if c.startswith("sub_") and c.endswith("_f1")]
    per_seed = {}
    for seed, g in cell.groupby("seed"):
        vals = g[sub_cols].apply(lambda col: col.dropna().mean() if col.notna().any() else np.nan)
        per_seed[int(seed)] = vals.dropna()
    seeds_present = sorted(per_seed)
    info["seeds_present"] = seeds_present
    if tuple(seeds_present) != tuple(expected_seeds):
        info["status"] = "not_answered_incomplete_coverage"
        return info
    subj_sets = [set(v.index) for v in per_seed.values()]
    if any(s != subj_sets[0] for s in subj_sets):
        info["status"] = "not_answered_incomplete_coverage"
        info["reason"] = "subjects differ across seeds (missing folds)"
        return info
    if expected_subjects and dataset in expected_subjects:
        have = {int(c[len("sub_"):-len("_f1")]) for c in subj_sets[0]}
        missing = sorted(set(expected_subjects[dataset]) - have)
        if missing:
            info["status"] = "not_answered_incomplete_coverage"
            info["missing_subjects"] = missing
            return info
    mat = pd.DataFrame(per_seed)  # rows: sub_X_f1, columns: seeds
    scores = mat.mean(axis=1)
    scores.index = [int(c[len("sub_"):-len("_f1")]) for c in scores.index]
    scores = scores.sort_index()
    info.update({
        "status": "ok",
        "n_subjects": int(len(scores)),
        "scores": scores,
        "seed_means": {int(k): float(v.mean()) for k, v in per_seed.items()},
        "between_seed_sd_of_mean": float(np.std([v.mean() for v in per_seed.values()], ddof=1)),
    })
    return info


def _cells(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    return sorted(df["dataset"].unique()), sorted(df["architecture"].unique())


def generate_table_rq1_gap(df: pd.DataFrame, expected_subjects: Optional[Dict[str, set]] = None) -> pd.DataFrame:
    """
    RQ1: P1 record-wise vs P2 LOSO per-subject gap (baseline). One-sided Wilcoxon
    (P1 > P2), matched-pairs rank-biserial, 10,000-resample bootstrap 95% CI of the
    mean per-subject difference, Holm correction across analysed pairs.
    """
    df, _ = eligible_runs(df)
    rows: List[Dict[str, Any]] = []
    if df.empty:
        return pd.DataFrame(rows)
    datasets, archs = _cells(df)
    for d in datasets:
        for a in archs:
            p1 = subject_scores(df, d, a, "p1", "baseline", expected_subjects=expected_subjects)
            p2 = subject_scores(df, d, a, "p2", "baseline", expected_subjects=expected_subjects)
            row: Dict[str, Any] = {"Dataset": d, "Architecture": a,
                                   "P1 status": p1["status"], "P2 status": p2["status"],
                                   "P1 runs": p1["n_runs"], "P2 runs": p2["n_runs"]}
            if p1["status"] == "ok" and p2["status"] == "ok":
                common = sorted(set(p1["scores"].index) & set(p2["scores"].index))
                s1 = p1["scores"].loc[common].values
                s2 = p2["scores"].loc[common].values
                res = paired_wilcoxon_test(s1, s2, alternative="greater")
                row.update({
                    "n_subjects": len(common),
                    "Mean P1 F1": float(np.mean(s1)), "Mean P2 F1": float(np.mean(s2)),
                    "SD P2 F1 (subjects)": float(np.std(s2, ddof=1)),
                    "Gap (pp)": res["mean_diff_pp"],
                    "CI95 low (pp)": res["ci_95_pp"][0], "CI95 high (pp)": res["ci_95_pp"][1],
                    "r_rb": res["rank_biserial"], "W": res["statistic"], "p_raw": res["p_value"],
                    "status": "answered",
                })
            else:
                row["status"] = "not_answered"
            rows.append(row)
    table = pd.DataFrame(rows)
    answered = table["status"] == "answered"
    if answered.any():
        rejects, p_holm = holm_adjust_pvalues(table.loc[answered, "p_raw"].tolist(), alpha=0.05)
        table.loc[answered, "p_Holm"] = p_holm
        table.loc[answered, "Significant (Holm, 0.05)"] = ["Yes" if r else "No" for r in rejects]
    return table


def generate_table_rq2_rankings(df: pd.DataFrame, expected_subjects: Optional[Dict[str, set]] = None) -> Dict[str, Any]:
    """RQ2: architecture ranking under P2 baseline per dataset (Friedman, Kendall's W, Holm post-hoc)."""
    df, _ = eligible_runs(df)
    out: Dict[str, Any] = {}
    if df.empty:
        return out
    datasets, archs = _cells(df)
    for d in datasets:
        cells = {a: subject_scores(df, d, a, "p2", "baseline", expected_subjects=expected_subjects) for a in archs}
        status = {a: c["status"] for a, c in cells.items()}
        if not all(s == "ok" for s in status.values()) or len(archs) < 2:
            out[d] = {"status": "not_answered", "cell_status": status}
            continue
        common = sorted(set.intersection(*[set(c["scores"].index) for c in cells.values()]))
        res = friedman_ranking_test({a: cells[a]["scores"].loc[common].values for a in archs})
        res["status"] = "answered"
        res["mean_macro_f1"] = {a: float(cells[a]["scores"].loc[common].mean()) for a in archs}
        res["subjects"] = common
        out[d] = res
    return out


def generate_table_rq3_mitigations(df: pd.DataFrame, mitigations=("m1", "m2", "m3"),
                                   expected_subjects: Optional[Dict[str, set]] = None) -> pd.DataFrame:
    """
    RQ3: M1/M2/M3 vs baseline under P2 per subject. Pre-specified triple criterion
    (mean gain >= 2 pp, Holm-adjusted one-sided p < 0.05, rank-biserial >= 0.3);
    Holm family = all analysed (dataset, architecture) pairs of one mitigation.
    Cells with degenerate or incomplete runs are listed as not answered.
    """
    df, _ = eligible_runs(df)
    rows: List[Dict[str, Any]] = []
    if df.empty:
        return pd.DataFrame(rows)
    datasets, archs = _cells(df)
    for m in mitigations:
        family = []
        for d in datasets:
            for a in archs:
                base = subject_scores(df, d, a, "p2", "baseline", expected_subjects=expected_subjects)
                mit = subject_scores(df, d, a, "p2", m, expected_subjects=expected_subjects)
                if mit["status"] == "no_runs":
                    continue  # mitigation not part of the design for this cell
                if base["status"] != "ok" or mit["status"] != "ok":
                    rows.append({"dataset": d, "architecture": a, "mitigation": m, "status": "not_answered",
                                 "baseline_status": base["status"], "mitigation_status": mit["status"]})
                    continue
                common = sorted(set(base["scores"].index) & set(mit["scores"].index))
                ev = evaluate_mitigation_condition(base["scores"].loc[common].values, mit["scores"].loc[common].values)
                ev["mean_baseline_f1"] = float(base["scores"].loc[common].mean())
                ev["mean_mitigated_f1"] = float(mit["scores"].loc[common].mean())
                family.append({"dataset": d, "architecture": a, "mitigation": m, "eval": ev})
        if family:
            for e in evaluate_rq3_family(family):
                e["status"] = "answered"
                rows.append(e)
    return pd.DataFrame(rows)


def rq3_verdict(rq3_table: pd.DataFrame) -> Dict[str, Any]:
    """Applies the pre-specified affirmative condition per mitigation, stating coverage."""
    out: Dict[str, Any] = {}
    if rq3_table.empty:
        return {"status": "not_answered", "reason": "no eligible mitigation runs"}
    for m, g in rq3_table.groupby("mitigation"):
        answered = g[g["status"] == "answered"]
        entry: Dict[str, Any] = {
            "answered_pairs": answered[["dataset", "architecture"]].values.tolist(),
            "not_answered_pairs": g[g["status"] != "answered"][["dataset", "architecture"]].values.tolist(),
        }
        if answered.empty:
            entry["status"] = "not_answered"
        else:
            v = verify_rq3_affirmative(answered.to_dict(orient="records"))
            entry.update(v)
            n_arch = answered["architecture"].nunique()
            entry["status"] = "answered" if n_arch >= 2 else "answered_for_covered_architectures_only"
            entry["note"] = (None if n_arch >= 2 else
                             "The pre-specified affirmative condition needs >= 2 architectures; "
                             "with one architecture covered it cannot be met by design.")
        out[m] = entry
    return out
