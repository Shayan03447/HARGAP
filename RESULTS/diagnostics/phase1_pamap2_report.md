# Phase 1: why every PAMAP2 run scored macro-F1 0.0144

## Cause (verified)

PAMAP2 records wireless IMU dropouts as **NaN values on otherwise regular 100 Hz timestamps**. The original loader only healed timestamp gaps, so these NaNs went straight into decimation. `scipy.signal.decimate(..., zero_phase=True)` filters each segment forwards and backwards, which spreads a single NaN across the entire segment. As a result:

1. **Every** cached window contained NaN: 8,103 of 8,103 windows, 17,616,384 NaN values in total (original code, commit 40f2922).
2. The global z-score mean, fitted on the training windows, was NaN. The training loss was NaN from the first epoch.
3. NaN logits make `argmax` return index 0, so every test window was predicted as class 0 (lying).
4. With all predictions in class 0, macro-F1 = (2p/(1+p))/12, where p is the share of class-0 windows in the test subject:

| Test subject | Predictions | p | (2p/(1+p))/12 | Recorded macro-F1 |
|---|---|---|---|---|
| 101 | 1,932 × class 0 | 0.1092 | 0.016410 | 0.016410 |
| 102 | 2,037 × class 0 | 0.0893 | 0.013670 | 0.013670 |
| 105 | 2,107 × class 0 | 0.0873 | 0.013386 | 0.013386 |
| 108 | 2,027 × class 0 | 0.0923 | 0.014077 | 0.014077 |
| **Mean** | | | | **0.0144** |

The result did not depend on the model's inputs, so it was identical for every architecture, mitigation and seed. That is why the standard deviation was 0.0000. The permutation test reported in Chapter 6 (0.0144, "passed") was the same degenerate model.

## Fix

* `interpolate_nan_within_activity` (src/hargap/data/transform.py) fills interior NaN runs of at most 128 samples by linear interpolation. It works per channel and only inside a single activity run: it never crosses a label change or a timestamp break. Rows that are still non-finite afterwards are dropped and become timestamp gaps handled by the existing ≤128-sample rule.
* The loader raises an error if anything is non-finite after resampling. `WindowStore` rejects non-finite caches. The trainer refuses non-finite inputs, logits and loss.
* Every run records `n_predicted_classes` and a `degenerate` flag (fewer than two predicted classes, or balanced accuracy not above chance). The analysis excludes degenerate cells.

## After the fix

* New cache: 8,102 windows, **0 NaN values**. Per subject, all raw NaNs fell in short gaps and were interpolated. Only 29 rows were dropped in total (subjects 103: 2, 106: 11, 108: 16).
* One-epoch diagnostic CNN, P2, all 4 folds: macro-F1 **0.3903, 0.3129, 0.4196, 0.4224**, with 10–12 distinct classes predicted and no degenerate fold (`RESULTS/diagnostics/pamap2_cnn_p2_smoke_1epoch.jsonl`; diagnostic only, not thesis results).

## Open point: subject screening

The screening rule keeps a subject only if it has all 12 protocol activities with at least 5 windows each. It retains **4 of 9 subjects** (101, 102, 105, 108), both before and after the fix. Subjects 103 (8 activities), 104 (10), 106 (11), 107 (11) and 109 (1) are excluded. `configs/datasets/pamap2.yaml` states `retained_subjects: 8`, which does not match the code. Under P2 each fold therefore trains on 2 subjects and validates on 1.

Evidence: `RESULTS/diagnostics/pamap2_h1_evidence.json`.
