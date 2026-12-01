"""Report tables must average seeds, exclude smoke runs and refuse degenerate/incomplete cells."""

import numpy as np
import pandas as pd

from hargap.report.tables import (
    eligible_runs,
    generate_table_rq1_gap,
    generate_table_rq3_mitigations,
    rq3_verdict,
    subject_scores,
)

SUBJECTS = list(range(1, 7))


def _rows(protocol, mitigation, score_fn, seeds=(1, 2, 3), degenerate=False, smoke=False, arch="cnn", ds="toy"):
    rows = []
    for seed in seeds:
        if protocol == "p2":
            for s in SUBJECTS:
                rows.append({"run_id": f"{ds}_{arch}_{protocol}_{mitigation}_f{s}_s{seed}", "dataset": ds,
                             "architecture": arch, "protocol": protocol, "mitigation": mitigation, "seed": seed,
                             "fold_id": s, "macro_f1": score_fn(s, seed), f"sub_{s}_f1": score_fn(s, seed),
                             "smoke": smoke, "degenerate": degenerate, "wall_clock_sec": 1.0})
        else:
            row = {"run_id": f"{ds}_{arch}_{protocol}_{mitigation}_s{seed}", "dataset": ds, "architecture": arch,
                   "protocol": protocol, "mitigation": mitigation, "seed": seed, "fold_id": seed, "macro_f1": 0.9,
                   "smoke": smoke, "degenerate": degenerate, "wall_clock_sec": 1.0}
            for s in SUBJECTS:
                row[f"sub_{s}_f1"] = score_fn(s, seed)
            rows.append(row)
    return rows


def test_seed_scores_are_averaged_not_maximised():
    df = pd.DataFrame(_rows("p2", "baseline", lambda s, seed: 0.5 + 0.1 * seed))
    info = subject_scores(df, "toy", "cnn", "p2", "baseline")
    assert info["status"] == "ok"
    np.testing.assert_allclose(info["scores"].values, 0.7)  # mean of 0.6, 0.7, 0.8 (max would be 0.8)


def test_smoke_and_unflagged_runs_are_excluded():
    df = pd.DataFrame(_rows("p2", "baseline", lambda s, seed: 0.7, smoke=True))
    legacy = pd.DataFrame(_rows("p2", "baseline", lambda s, seed: 0.7, arch="lstm")).assign(degenerate=None)
    eligible, counts = eligible_runs(pd.concat([df, legacy], ignore_index=True))
    assert eligible.empty
    assert counts["excluded_smoke"] == len(df) and counts["excluded_no_degeneracy_flag"] == len(legacy)


def test_degenerate_cell_is_not_answered():
    df = pd.DataFrame(_rows("p1", "baseline", lambda s, seed: 0.95)
                      + _rows("p2", "baseline", lambda s, seed: 0.0144, degenerate=True))
    rq1 = generate_table_rq1_gap(df)
    assert rq1.loc[0, "status"] == "not_answered"
    assert rq1.loc[0, "P2 status"] == "not_answered_degenerate_runs"
    assert "Gap (pp)" not in rq1.columns or pd.isna(rq1.loc[0].get("Gap (pp)"))


def test_missing_seed_or_subject_is_incomplete():
    rows = [r for r in _rows("p2", "baseline", lambda s, seed: 0.8) if not (r["seed"] == 3 and r["fold_id"] == 2)]
    info = subject_scores(pd.DataFrame(rows), "toy", "cnn", "p2", "baseline")
    assert info["status"] == "not_answered_incomplete_coverage"
    full = pd.DataFrame(_rows("p2", "baseline", lambda s, seed: 0.8))
    info2 = subject_scores(full, "toy", "cnn", "p2", "baseline", expected_subjects={"toy": set(range(1, 8))})
    assert info2["status"] == "not_answered_incomplete_coverage" and info2["missing_subjects"] == [7]


def test_rq1_gap_and_rq3_answered_when_complete():
    df = pd.DataFrame(_rows("p1", "baseline", lambda s, seed: 0.95)
                      + _rows("p2", "baseline", lambda s, seed: 0.70 + 0.01 * s)
                      + _rows("p2", "m1", lambda s, seed: 0.80 + 0.01 * s))
    rq1 = generate_table_rq1_gap(df)
    assert rq1.loc[0, "status"] == "answered"
    np.testing.assert_allclose(rq1.loc[0, "Gap (pp)"], 100 * (0.95 - np.mean([0.70 + 0.01 * s for s in SUBJECTS])))
    rq3 = generate_table_rq3_mitigations(df)
    row = rq3[rq3["mitigation"] == "m1"].iloc[0]
    assert row["status"] == "answered"
    np.testing.assert_allclose(row["mean_gain_pp"], 10.0)
    verdict = rq3_verdict(rq3)
    assert verdict["m1"]["status"] == "answered_for_covered_architectures_only"
