# Chapter 4 material: what the revised chapter must state

The supervisor asked for the revised Chapter 4 that the previous Chapter 8 table described as "corrected in writing (§4.3)". **The content of the original §4.3 discrepancy is not in this repository.** The author must supply it so that §4.3 can be drafted against it.

The points below are facts about the implementation as it now stands. Wherever Chapter 4 describes these steps, it has to match them.

## Pre-processing

* **PAMAP2 missing data:** dropouts are stored as NaN.
  * Interior NaN runs of at most 128 samples are linearly interpolated per channel, and only within a single activity run. Interpolation never crosses a label change or a timestamp break.
  * Rows still non-finite after that are dropped. The existing ≤128-sample timestamp-gap rule then applies.
  * Then 100→50 Hz decimation, ≥256-sample segments, and 128-sample windows at stride 64.
* **PAMAP2 subject screening:** a subject is retained only with all 12 protocol activities at ≥5 windows each.
  * This keeps **4 of 9 subjects (101, 102, 105, 108)**. Subject 103 has 8 activities, 104 has 10, 106 has 11, 107 has 11, and 109 has 1.
  * Under P2 this means 4 LOSO folds, each with 2 training subjects and 1 validation subject.
  * Any statement of 8 retained subjects must be corrected.
* **Non-finite guard:** caches, the loader and the trainer reject NaN/Inf. Training stops with an error rather than continuing.

## Protocols and replication

* **P2 seeds:** LOSO fold membership is deterministic. Seeds 1–3 differ only in training randomness. Library seeds are python = s, numpy = 10s+1, torch = 100s+11, so seed 1 gives 1/11/111.
* RNGs are seeded **before** model construction, so initialisation is reproducible per run.

## Mitigations

* **M1:** each training subject is normalised with statistics from its own training windows.
  * A subject absent from training (P2 validation/test) is normalised with statistics from its own unlabelled windows.
  * This is transductive (it assumes access to the test subject's unlabelled stream) but reads no labels.
* **M2:** augmentation of training windows only. Validation and test windows are never augmented.
* **M3:** M1 followed by M2.

## Validation checks

* **Permutation test:** a positive control is trained on true labels first and must reach ≥ chance + 0.10 with non-degenerate predictions. The permuted model must then score ≤ chance + 0.02. The status is PASS, FAIL_LEAKAGE or INVALID_MODEL_DID_NOT_LEARN.
* **Identity probe:** closed-set over all subjects, using a within-subject time-block split (60/20/20 per recording segment) with a 2-window gap. It compares raw, baseline and M1 inputs against chance 1/n_subjects, reported without a threshold. A linear probe on trained-model features is reported alongside.
* **Degeneracy gate:** a run is degenerate if it predicts fewer than 2 classes or its balanced accuracy is not above chance. Cells with degenerate runs are reported as not answered.

## Analysis

* Per-subject macro-F1 is the **mean over the three seeds** (never the maximum).
* Smoke runs are excluded.
* Statistics: one-sided Wilcoxon signed-rank, matched-pairs rank-biserial, 10,000-resample bootstrap 95% CI and Holm correction (RQ1, RQ3); Friedman test and Kendall's W with Holm post-hoc (RQ2). These are unchanged from the original design.

## Compute

* Hardware: laptop, Intel Core i7-9750H, NVIDIA Quadro P1000 4 GB.
* Campaign: 987 full-budget runs. The measured compute hours will be in `RESULTS/tables/coverage.csv` after the campaign.
* Software deviation from the lockfile: Python 3.13 and torch 2.14.1+cu126 (see `FINAL_REPORT.md` §2).
