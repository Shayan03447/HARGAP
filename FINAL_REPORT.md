# HARGAP: response to the supervisor's feedback on Chapters 5–9

Branch `fix/professor-feedback`. Every number in this report comes from a file in this repository; the source is given next to it. Results sections marked **PENDING** are filled in from `RESULTS/tables/` once the campaign has finished. No number in them is estimated or rounded up.

---

## 1. Summary

| Supervisor's concern | What was found | Status |
|---|---|---|
| PAMAP2 runs all at macro-F1 0.0144 | NaN sensor dropouts reached the models; every prediction was class 0 | **Cause verified and fixed** (§3.1) |
| Identity probe accuracy 0.0 | Probe tested on subjects absent from its training labels: 0.0 by construction | **Cause verified and fixed** (§3.2) |
| Permutation test "passed" on a degenerate model | No positive control; a model that cannot learn always "passes" | **Fixed** (§3.3) |
| UCI-HAR subject-wise 0.9975 vs disjointness | No leakage; one easy fold of a one-epoch model; old explanation wrong | **Resolved** (§3.4) |
| Full-budget campaign not run | 987-run campaign on GPU | **Running** (§5) |
| Permutation test / probe on trained models | Scripts ready | **PENDING** (§7) |
| Rewrite Ch. 5, 6, 7, 9; send revised Ch. 4 | Material in §8–§9 | **PENDING** (student) |

Further defects found and fixed during the work (§3.5): identical seed replicates, unseeded model initialisation, M1 using test-window statistics under P1, report tables taking the maximum over seeds, and smoke runs and degenerate runs entering the analysis.

---

## 2. Environment and provenance

| Item | Value | Source |
|---|---|---|
| Machine | Intel Core i7-9750H, 16 GB RAM, NVIDIA Quadro P1000 (4 GB, sm_61), Windows 11 | `nvidia-smi`, WMI |
| Campaign environment | Python 3.13.17, torch 2.14.1+cu126 (GPU), other packages as `requirements-lock.txt` | `.venv-gpu` |
| Analysis/test environment | Python 3.13.17, torch 2.15.0+cpu, `requirements-lock.txt` | `.venv` |
| Deviation from lockfile | Lockfile targets Python 3.11 / torch 2.15.0. Windows Application Control blocked the 3.11 interpreter's torch DLLs. torch 2.15 offers no CUDA build for Pascal GPUs, so the GPU runs use 2.14.1+cu126. | this report |
| UCI-HAR cache | 10,299 windows, sha256 `7f4ae2dd…0119` (identical to the earlier cache) | `data/cache/ucihar_windows.audit.json` |
| MHEALTH cache | 5,229 windows, sha256 `85ab813f…2f56` (identical to the earlier cache) | `data/cache/mhealth_windows.audit.json` |
| PAMAP2 cache (repaired) | 8,102 windows, 0 NaN, subjects 101/102/105/108, sha256 `eeffce7d…beaa` | `data/cache/pamap2_windows.audit.json` |
| Training code used by every campaign run | identical to commit `baf3098` for `src/hargap/{train,models,data,mitigations,protocols}`, `scripts/run_experiment.py`, `configs/base.yaml`, `configs/models/` (verified with `git diff baf3098 HEAD`) | git |
| Verification before the campaign | 36 tests passed, report GREEN | `RESULTS/verify_report.json` |

---

## 3. Fixes and findings

### 3.1 PAMAP2 degenerate runs (hypothesis 1: confirmed)

* With the original code (commit 40f2922), **all 8,103 of 8,103 windows contained NaN** (17,616,384 values). PAMAP2 stores dropouts as NaN on regular timestamps; zero-phase decimation spread them across whole segments.
* The training loss was NaN from epoch 1, and the normaliser mean was NaN. Every test window was predicted as class 0 in all four LOSO folds.
* Each fold's macro-F1 equals (2p/(1+p))/12 exactly: 0.016410, 0.013670, 0.013386, 0.014077. The mean is **0.0144**.
* Fix: NaN interpolation within a single activity run (≤128 samples, never across a label change or timestamp break). Rows still non-finite are dropped. The cache, trainer and loader reject non-finite data. Commit `f2a005c`, tests `tests/test_nan_handling.py`.
* After the fix: 0 NaN. A one-epoch diagnostic CNN predicts 10–12 classes, macro-F1 0.31–0.42.
* Evidence: `RESULTS/diagnostics/phase1_pamap2_report.md`, `pamap2_h1_evidence.json`.
* The screening rule (all 12 activities, ≥5 windows each) retains **4 of 9 subjects**. The config previously stated 8. Corrected in `1a5eea6`.

### 3.2 Identity probe at 0.0 (hypothesis 2: confirmed)

* The old probe mapped all subject IDs to classes but trained only on training subjects and tested on held-out subjects. Their class labels never occurred in training, so accuracy 0.0 was guaranteed. The old test raised `y_pred contains classes not in y_true`.
* Redesign (`e711db3`): a closed-set probe with a within-subject time-block split per recording segment and a 2-window gap. The gap prevents 50%-overlapping windows from sharing samples across partitions (tested). It compares raw, baseline and M1 inputs against chance 1/n_subjects, reported without a threshold; degenerate probes are marked INVALID. A second probe reads penultimate features of trained checkpoints.

### 3.3 Permutation test (hypothesis 3: confirmed)

* The old test passed whenever permuted-label macro-F1 ≤ chance + 0.02. A model that never learns satisfies that.
* Redesign (`e711db3`): a positive control is trained first on the true labels, with the same model, data and budget. It must reach ≥ chance + 0.10 and be non-degenerate; otherwise the status is `INVALID_MODEL_DID_NOT_LEARN`. Otherwise `PASS` or `FAIL_LEAKAGE`. Tests show that a constant model is INVALID and a subject-label confound is FAIL_LEAKAGE.

### 3.4 UCI-HAR 0.9975 and subject-wise leakage (hypothesis 4: explanation was wrong, no leakage)

* 0.9975 was **one run**: CNN, fold 1 (test subject 1), one epoch. It was not an average.
* Across all 30 UCI-HAR and 10 MHEALTH folds: 0 shared indices, subjects and (subject, segment) pairs, and 0 exact-duplicate windows (SHA-1). Cache and metadata match the raw UCI-HAR files on all 10,299 rows.
* The original code rerun on this machine gives 0.9899 for that fold. It is not bit-exact (unseeded initialisation, different hardware).
* A one-epoch CNN over all 30 folds: mean **0.9149**, SD 0.0942, range 0.6455–1.0000. Subject 1 is among the easiest subjects.
* Evidence: `RESULTS/diagnostics/phase3_leakage_report.md`, `leakage_ucihar.json`, `leakage_mhealth.json`, `ucihar_cnn_p2_smoke_1epoch.jsonl`. New automated test: `tests/test_leakage.py`.

### 3.5 Other defects fixed

| Defect | Effect | Fix |
|---|---|---|
| Matrix runs trained every replicate with seeds 1/11/111 | P2 "seeds 1–3" would have been identical runs | `02903ec` |
| Model built before RNGs were seeded | Initialisation depended on earlier runs in the process | `1e6e4cb` |
| M1/M3 overwrote training statistics with validation/test statistics | Under P1, every subject normalised with test-window statistics | `02903ec` |
| RQ tables took the **maximum** per-subject score over seeds | Cherry-picking | `ecadc6b` (mean over seeds) |
| Smoke and degenerate runs analysed with full runs | 0.0144 runs entered RQ3 | `ecadc6b` (excluded; cell reported "not answered") |
| `run_experiment.py` syntax error in failure logging | Script did not parse | `a2f3f87` (+ end-to-end test) |

### 3.6 M1 is transductive (hypothesis 5: confirmed, documented)

M1 normalises a subject that is absent from training (P2 validation/test subjects) with statistics from that subject's own **unlabelled** windows. No labels are read, so this is not label leakage. It is, however, part of the M1 protocol: M1 assumes access to the test subject's unlabelled stream. Every run records the fitted subjects in `mitigation_fit_scope`.

---

## 4. Verification

PENDING final rerun after the campaign. Before the campaign: 36 tests passed (`RESULTS/verify_report.json`), including leakage, NaN handling, positive-control permutation and identity-probe tests.

---

## 5. Campaign

Design: UCI-HAR (30 subjects) and MHEALTH (10): four architectures × P1 and P2 × seeds 1–3, plus CNN M1–M3. PAMAP2 (4 subjects): four architectures baseline plus CNN M1–M3. Full budget: up to 150 epochs, patience 10. 987 runs. Order and progress: `scripts/run_campaign.py`, `scripts/campaign_status.py`.

PENDING: coverage, degenerate and failed runs, compute hours (`RESULTS/tables/coverage.csv`, `RESULTS/campaign_progress.json`).

---

## 6. Results

PENDING (`RESULTS/tables/`):

* RQ1, P1 vs P2 gap: `rq1_gap.csv`, figure `RESULTS/figures/rq1_p1_vs_p2.png`
* RQ2, architecture ranking under P2: `rq2_rankings.json`
* RQ3, M1–M3 vs baseline: `rq3_mitigations.csv`, `rq3_verdict.json`, figure `rq3_mitigation_gains_cnn.png`

RQ3 is reported as **not answered** for any cell without complete, non-degenerate runs.

---

## 7. Validation on trained models

PENDING: `scripts/validate_trained.py permutation|probe|repprobe` → `RESULTS/validation/`.

---

## 8. Supervisor's checklist

| # | Requirement (email) | Status | Evidence |
|---|---|---|---|
| Ch5-1 / Do-1 | Full-budget runs: 4 architectures, P1+P2, all LOSO folds, 3 seeds, UCI-HAR + MHEALTH | Running | §5 |
| Do-1 | M1–M3 on at least the CNN | Running | §5 |
| Ch5-2 / Do-2 | Explain and fix the PAMAP2 degenerate runs | **Done** | §3.1 |
| Ch5-3 | RQ3 "not answered" until trained models exist | **Done in code**; final answer PENDING | `rq3_verdict.json` |
| Ch6-1 / Do-4 | Permutation test on a trained model | Method fixed; rerun PENDING | §3.3, §7 |
| Ch6-2 / Do-2 | Investigate the identity probe | **Done** | §3.2 |
| Do-4 | Identity probe on trained models | PENDING | §7 |
| Ch6-3 / Do-3 | Resolve the leakage contradiction | **Done** | §3.4 |
| Ch7 | Discussion rewritten around full results; drop 0.9975 argument (§7.3) | PENDING (student) | §6 |
| Ch8-1 / Do-5 | Send revised Chapter 4 (§4.3) | PENDING (student) | `docs/thesis_material/` |
| Ch8-2 | Add the misreading of degenerate runs to weaknesses | Material ready | `docs/thesis_material/chapter8_weakness_material.md` |
| Ch9 / Do-5 | Rewrite conclusions from full results | PENDING (student) | §6 |
| Email | Confirm when runs have started | Email draft given; campaign started 2 Dec 2026 | §5 |
