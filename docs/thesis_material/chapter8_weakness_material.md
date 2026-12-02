# Chapter 8 material: misreading of degenerate runs

Material for the new weakness the supervisor asked for (condition 2). These are the facts, numbers and points the section must cover. The prose is to be written by the author. Every number has its source.

## What was claimed in the previous submission

1. PAMAP2: "every replicate within every group recorded the same macro-F1 (mean 0.0144, standard deviation 0.0000)". This was reported as a negative RQ3 result, i.e. that the mitigations have no effect.
2. Permutation test: test macro-F1 0.0144 against chance 0.0833, reported as **passed**.
3. Identity probe: accuracy 0.0 against chance 0.10, interpreted as "consistent with the fitting-scope design".

## What was actually happening

| Claim | Real cause | Evidence |
|---|---|---|
| PAMAP2 0.0144 | NaN sensor dropouts in every window → NaN loss → every window predicted as class 0. 0.0144 = mean of (2p/(1+p))/12 over the four folds, where p is the class-0 share. | `RESULTS/diagnostics/phase1_pamap2_report.md` |
| Permutation "pass" | The same degenerate model. A model that cannot learn scores at or below chance whatever the labels, so the test had no power. | same; `src/hargap/verify/checks.py` |
| Probe 0.0 | A closed-set classifier was tested on subjects whose labels never appeared in its training set, so 0.0 was guaranteed by construction. | `FINAL_REPORT.md` §3.2 |

## Points the weakness section should make

* **The error was one of interpretation, not only of code.** All three results sat below chance. A score *below* chance is a signature of a broken pipeline, not of an absent effect. The red flag was in the thesis itself: SD 0.0000 across architectures, mitigations and seeds is impossible for models that learn.
* **The checks had no positive control.** A validation check that a non-learning model passes cannot validate anything. Both checks now require evidence of learning: the permutation test trains a positive control on true labels first, and degenerate probes are marked INVALID.
* **The pipeline accepted invalid data silently.** NaN passed through caching, normalisation and training without an error. Now the loader, cache and trainer refuse non-finite values, and every run records the number of predicted classes and a degenerate flag. The analysis refuses to compute statistics on cells containing degenerate runs.
* **The same pattern occurred in the leakage explanation.** The UCI-HAR 0.9975 was explained with a mechanism that the protocol rules out, instead of being checked. It turned out to be a single easy fold of a one-epoch model (`RESULTS/diagnostics/phase3_leakage_report.md`).
* **Other defects found by the review** (they did not cause the above, but would have invalidated the campaign):
  * seed replicates trained with identical seeds;
  * model initialisation not seeded per run;
  * M1 using test-window statistics under P1;
  * report tables taking the maximum score over seeds;
  * smoke runs mixed into the analysis.
  Commits are listed in `FINAL_REPORT.md` §3.5.
* **Lesson / what would be done differently:**
  * sanity gates before interpretation: finite data, more than one predicted class, above chance;
  * positive controls for every negative check;
  * never interpret results from one-epoch runs;
  * report per-fold distributions, not single folds.

## Table row for the Chapter 8 weaknesses table (suggested wording to adapt)

| Weakness | Consequence | Remedy taken |
|---|---|---|
| Degenerate runs (PAMAP2, permutation test, identity probe) were interpreted as findings | RQ3 was reported as answered and two validation checks as successful when no model had learned | Root causes found and fixed; positive controls and degeneracy gates added; all affected results rerun at full budget |
