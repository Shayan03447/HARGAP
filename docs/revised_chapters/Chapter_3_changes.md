# Chapter 3: changes made in COM748_Chapter_3_REVISED.docx

Every change below is checked against the code, configs, manifests or run log named in the reason. The original file is untouched.

## 1. The original said every decision was fixed before experimentation; the first campaign was withdrawn and the verification design changed afterwards, so the claim is made precise.

- **Before:** Every design decision below was fixed before experimentation began, following the transparency position of the published protocol audit of Tello et al. namely that the analysis plan should not be adapted after results are observed [30].
- **After:** The design decisions below, including the success thresholds, were fixed before the experiments reported in this thesis were run, following the transparency position of the published protocol audit of Tello et al. namely that the analysis plan should not be adapted after results are observed [30]. The first campaign was withdrawn after review and rerun on corrected code (Section 6.1.1); that revision changed the data handling and the verification checks described in Sections 3.2.2 and 3.7, and it did not change the thresholds, the models or the statistical plan.

## 2. Mitigations M1 to M3 were run on the 1D-CNN only (campaign design); the chapter described a fully crossed design.

- **Before:** All other elements, including pre-processing, optimisation and stopping rules, are held constant across the design so that measured differences can be attributed to the factor under study.
- **After:** All other elements, including pre-processing, optimisation and stopping rules, are held constant across the design so that measured differences can be attributed to the factor under study. The factors are not fully crossed: the three mitigations were run on the 1D-CNN only, on all three datasets and under both protocols, while the four architectures were run under both protocols on all three datasets at baseline.

## 3. PAMAP2 retains 4 subjects (configs/datasets/pamap2.yaml), not 8 to 9.

- **Before:** of which there are 30, 8–9 and 10 for the three datasets
- **After:** of which there are 30, 4 and 10 for the three datasets

## 4. 770 runs / 48 folds replaced by the executed matrix (987 runs, 44 folds); checked against coverage.csv.

- **Before:** the core design comprises roughly 770 short training runs: 48 leave-one-subject-out folds across the three datasets, four architectures and four mitigation conditions, with the record-wise protocol repeated over three random seeds.
- **After:** the campaign comprises 987 full-budget training runs. For every dataset and architecture the record-wise protocol is run with three seeds and each of the leave-one-subject-out folds (30, 4 and 10, so 44 in all) is run with three seeds at baseline, giving 651 runs on UCI-HAR, 231 on MHEALTH and 105 on PAMAP2; the 1D-CNN is additionally run under each of M1, M2 and M3 in the same way.

## 5. Screening rule and retained subjects stated as implemented (loaders.py, pamap2.yaml).

- **Before:** any subject with insufficient coverage of those activities is excluded and the exclusion documented;
- **After:** a subject is retained only if all twelve activities are present with at least five windows each, and the exclusion is documented; four of the nine subjects (101, 102, 105 and 108) pass this screen;

## 6. NaN dropouts were not described; in the first campaign they were not repaired and PAMAP2 models were trained on non-finite data (F1).

- **Before:** PAMAP2 requires one further treatment: its wireless links drop periodically, leaving short gaps in the streams. The adopted rule is that a gap
- **After:** PAMAP2 requires one further treatment: its wireless links drop periodically, leaving short gaps in the streams, and the dataset records a dropout either as a missing timestamp or as a missing value (NaN) on an otherwise regular timestamp. Missing values are repaired first: an interior run of at most 128 consecutive missing samples inside one activity is filled by linear interpolation per channel, interpolation never crosses a change of activity, and a row that still contains a missing value afterwards is removed. For missing timestamps the adopted rule is that a gap

## 7. States the correction and the new guard.

- **Before:** since silent handling of such gaps is one of the undocumented degrees of freedom that protocol-comparison studies criticise [21], [30].
- **After:** since silent handling of such gaps is one of the undocumented degrees of freedom that protocol-comparison studies criticise [21], [30]. The repair of missing values was added after the first campaign, in which these values reached the models (Section 6.1.1), and the pipeline now stops if any non-finite value remains.

## 8. M1 is transductive (per-subject stats from the evaluated subject's own windows).

- **Before:** Normalisation statistics and class weights are computed from training subjects only in every fold;
- **After:** Normalisation statistics and class weights are computed from training subjects only in every fold (the one exception is the per-subject normalisation M1 of Section 3.5, which by design uses each subject's own signal);

## 9. 48 folds assumed 8 PAMAP2 subjects; 30 + 4 + 10 = 44.

- **Before:** 30 for UCI-HAR, the screened count for PAMAP2 and 10 for MHEALTH, 48 folds across the core scope in total.
- **After:** 30 for UCI-HAR, 4 for PAMAP2 and 10 for MHEALTH, 44 folds across the core scope in total.

## 10. Original claimed the panel is the same individuals in every fold. It is fixed by identifier, so training sets are shared across folds (checked against MANIFESTS/ and p2.py).

- **Before:** The panel is deliberately the same individuals across folds, so that early-stopping decisions are made under identical conditions in every fold; the remaining subjects form the training set.
- **After:** The panel is the first such identifiers in ascending order among the non-test subjects, five for UCI-HAR and one for each of MHEALTH and PAMAP2, so it is the same individuals in almost every fold; when the test subject is itself one of those identifiers the next identifier takes its place. The remaining subjects form the training set. A consequence is that folds whose test subjects lie inside the panel share one training set: UCI-HAR folds 1 to 6 train on the same 24 subjects, and the 44 folds use 37 distinct training sets (UCI-HAR 25 of 30, MHEALTH 9 of 10, PAMAP2 3 of 4). With the same seed such folds follow the same training trajectory and differ in the test subject and in the validation curve used for early stopping, so they are valid replicates of the test-subject question but not fully independent trained models.

## 11. Seed averaging was applied in the analysis but not stated.

- **Before:** The result is a paired per-subject score vector for every architecture-dataset pair, which is the input required by the significance tests of Section 3.6.
- **After:** Both protocols are run with three training seeds, and the score of a subject is the mean over the three seeds. The result is a paired per-subject score vector for every architecture-dataset pair, which is the input required by the significance tests of Section 3.6.

## 12. In the first campaign all replicates used identical seeds (F2); the seed rule is now stated.

- **Before:** Every run records its configuration, seeds and fold manifest identifier, so the complete experiment can be reconstructed from the repository.
- **After:** The three replicate seeds s = 1, 2, 3 give each run its own seeds for Python, NumPy and PyTorch (s, 10s + 1 and 100s + 11), so that replicates differ. Every run records its configuration, seeds and fold manifest identifier, so the complete experiment can be reconstructed from the repository.

## 13. M1 is transductive in the code (normalizer.py); the stretch variant was not run.

- **Before:** an assumption stated openly, and a stricter variant using only the subject’s first 60 seconds is retained as a stretch check.
- **After:** an assumption stated openly: the statistics of a test subject come from the same unlabelled windows that are then classified, so M1 is a transductive method and is not comparable with a method that sees the test subject only at inference time. The stricter variant using only the subject’s first 60 seconds was not run.

## 14. Affirmative RQ3 condition needs >= 2 architectures; only the CNN was run. Holm family size stated as in mitigations.py.

- **Before:** and H3 predicts that the combination M3 is the strongest.
- **After:** and H3 predicts that the combination M3 is the strongest. The mitigations were run on the 1D-CNN only, so the condition on at least two architectures cannot be met by design: the outcome for the CNN is reported for each dataset, and RQ3 is not claimed to hold in general. The Holm family is the set of comparisons of one mitigation (three, for the CNN on three datasets).

## 15. Small-n limit made explicit (n = 4).

- **Before:** Statistical power is allocated deliberately:
- **After:** With four subjects the smallest attainable one-sided Wilcoxon p-value is 1/16 = 0.0625, so no comparison on PAMAP2 can reach p < 0.05 whatever the effect, and PAMAP2 is read through effect sizes and intervals only. Statistical power is allocated deliberately:

## 16. Suite is ten modules and 45 tests (verify_report.json).

- **Before:** The suite asserts five properties:
- **After:** The suite has ten test modules (45 tests). Five of its properties concern the splits and the data pipeline:

## 17. Lists the remaining test modules.

- **Before:** and the integrity of the fold manifests, which list the subject identifiers of every fold, are written as JSON, hashed, and published as an appendix.
- **After:** and the integrity of the fold manifests, which list the subject identifiers of every fold, are written as JSON, hashed, and published as an appendix. The remaining modules test the statistical implementations, the duplicate-window and overlap diagnostic, the handling of non-finite values, and the permutation test and the identity probe themselves.

## 18. The old permutation test had no positive control and 'halted the experiments'; the reproduction check was said to run before the main experiments; the probe was undefined. Now matches validate_trained.py and checks.py.

- **Before:** Three further checks … (whole paragraph)
- **After:** rewritten

## 19. Degeneracy rule is part of the method but was absent from the chapter.

- **Before:** (new paragraph)
- **After:** Two controls were added after the review of the first campaign. A run is degenerate if the model predicts fewer than two classes or its balanced accuracy is not above chance; every run record carries this flag, the trainer stops on non-finite inputs, losses or outputs, and the analysis excludes degenerate runs and reports a cell that contains one as not answered. A check that cannot be interpreted because the model did not learn is reported as invalid and never as passed.

## 20. PAMAP2 cohort is four subjects.

- **Before:** the cohorts comprise 30, nine and ten mostly
- **After:** the cohorts comprise 30, four (of nine screened) and ten mostly

## 21. 'Fully pre-specified' overstated: verification was redesigned after the first campaign.

- **Before:** The methodology is a fully pre-specified experiment
- **After:** The methodology is a pre-specified experiment

## 22. 

- **Before:** leakage is controlled by a test suite rather than by assertion,
- **After:** leakage is controlled by a test suite and by validation checks that can fail, rather than by assertion,

## 23. Table: 4 of 9 retained.

- **Before:** PAMAP2 (9 subjects, screened)
- **After:** PAMAP2 (9 subjects, 4 retained after the coverage screen)

## 24. Table: M1-M3 were run on the CNN only.

- **Before:** All four conditions run on identical LOSO folds,
- **After:** All four conditions run on identical LOSO folds (for the 1D-CNN, the only architecture run with M1 to M3),

## 25. Table: 4 of 9 retained.

- **Before:** 9 subjects
- **After:** 9 subjects (4 retained)

## 26. Table: retained subjects named.

- **Before:** 18 recorded activities; the 12 protocol activities used; subjects with insufficient activity coverage excluded and documented [9]
- **After:** 18 recorded activities; the 12 protocol activities used; subjects with insufficient activity coverage excluded and documented [9] (retained: 101, 102, 105, 108)

## 27. Table: Criterion not attainable with one architecture.

- **Before:** Holm; success requires ≥2 datasets for ≥2 architectures
- **After:** Holm over one mitigation's comparisons; success requires ≥2 datasets for ≥2 architectures, which is not attainable because only the 1D-CNN was run

