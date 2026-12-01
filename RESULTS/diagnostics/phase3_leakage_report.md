# Phase 3: the UCI-HAR subject-wise score of 0.9975

## Question

Chapter 5 explained the UCI-HAR subject-wise (P2) macro-F1 of 0.9975 as "a one-epoch model scoring 0.9975 on held-out windows of a subject whose activity windows also sit in training", and Chapter 6 attributed it to near-duplicate windows of familiar subjects. Under a subject-wise protocol the test subject's windows must not be in training, and the disjointness test says they are not. One of the two statements has to be wrong.

## Findings

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Was 0.9975 an average over folds? | **No.** It came from a single run: `ucihar__cnn__p2__baseline__fold01__seed1`, CNN, fold 1 (test subject 1 only), `smoke: true`, 1 epoch. | Earlier `runs.jsonl` (18 records, copy at `D:\machine learning\RESULTS\runs.jsonl`) |
| 2 | Is that fold's manifest subject-wise? | **Yes.** Test subject [1], validation subjects [2–6], 24 training subjects, 8,365 / 1,587 / 347 windows. The current manifest is byte-identical to the earlier one, and the cache hash is identical (`7f4ae2dd…0119`). | `MANIFESTS/ucihar_p2_fold01_seed1.json` |
| 3 | Do train/val and test share windows, subjects or segments in any P2 fold? | **No**, in all 30 UCI-HAR folds and all 10 MHEALTH folds: 0 shared indices, 0 shared subjects, 0 shared (subject, segment) pairs. | `RESULTS/diagnostics/leakage_ucihar.json`, `leakage_mhealth.json`; `tests/test_leakage.py` |
| 4 | Exact duplicate windows (SHA-1 of the window bytes) | **None.** UCI-HAR has 10,299 distinct windows out of 10,299, and MHEALTH 5,229 out of 5,229. No test window has an exact copy in train/val in any fold. | same files |
| 5 | Are cache windows and metadata aligned with the raw release? | **Yes.** All 10,299 rows were checked against the 9 raw signal files and the subject and activity files: 0 mismatches. | `leakage_ucihar.json` → `cache_metadata_alignment` |
| 6 | Near-duplicates (fold 1) | No test window is at distance 0 from a training window. The median distance to the nearest training window is 28.7. The median distance to the nearest non-overlapping window of the subject's own data is 23.9. For 40.9% of subject 1's windows, the nearest training window (another subject) is closer than the nearest window of subject 1's own data. Static postures (sitting, standing, lying) produce low-variance windows that look alike across people; that similarity is a property of the data, not leakage. | `leakage_ucihar.json` → `nearest_neighbour` |
| 7 | Did M1 fit test-subject statistics in that run? | **Not relevant to 0.9975:** that run used the baseline (global z-score fitted on training windows only). | run record `mitigation: baseline` |
| 8 | Can the value be reproduced? | The original code (commit 40f2922), rerun on this machine with the same config and manifest, gave **0.9899**, not 0.9975. It is not bit-exact. Two causes are possible, and it is not known which applies: (a) the original code seeded the RNGs only after building the model, so weight initialisation depended on the runs executed earlier in the same process (fixed in 1e6e4cb); (b) different hardware. Either way, a one-epoch CNN scores about 0.99 on subject 1 without any leakage. | rerun in a scratch worktree |
| 9 | Is subject 1 typical? | **No, it is among the easiest.** A one-epoch CNN on all 30 UCI-HAR LOSO folds (current code, diagnostic only) gives mean macro-F1 **0.9149** (SD 0.0942, min 0.6455 for subject 10, max 1.0000). Subject 1 scored 1.0000, tied for the highest. Subjects 10, 14, 16, 9 and 21 scored 0.65–0.85. | `RESULTS/diagnostics/ucihar_cnn_p2_smoke_1epoch.jsonl` (not thesis results: 1 epoch) |

## Conclusion

* **There is no leakage in the subject-wise protocol.** It was checked at four levels: indices, subjects, recording segments, and exact window bytes. Cache/metadata alignment with the raw files was also checked.
* **The earlier explanation was wrong** and must be withdrawn. Subject 1's windows were not in training. The 0.9975 is a single fold for one held-out subject who happens to be one of the easiest in UCI-HAR, scored by a one-epoch model. It is not a protocol-level estimate. The same one-epoch model averages 0.9149 across subjects, with a 0.65–1.00 spread. That spread is the cross-subject variation P2 exists to measure.
* Section 7.3 must not use 0.9975. P2 claims must come from the full-budget average over all LOSO folds and three seeds.

## Related fixes found while checking (they did not cause 0.9975)

* M1/M3 under P1: validation and test fitting overwrote each subject's training statistics, so subjects were normalised with test-window statistics (02903ec).
* Matrix replicates: every "seed" used training seeds 1/11/111, so P2 seeds 1–3 were identical runs (02903ec).
* Model initialisation was not seeded per run (1e6e4cb).
