Subject: COM748 – revised Chapters 4 to 9 after the corrected campaign (all 987 runs complete)

Dear Dr Fakoya,

Thank you for the detailed review. The corrected campaign is complete, and I attach revised Chapters 4 to 9 (and a corrected Chapter 3, because it described methods that differed from the code). Every number in them comes from RESULTS/runs.jsonl or from the validation files in RESULTS/validation/.

1. When the runs started and finished
The corrected full-budget campaign (up to 150 epochs, early-stopping patience 10) started on 2 December 2026 at 04:09 local time and finished on 3 December 2026 at 16:11. It has 987 runs (UCI-HAR 651, MHEALTH 231, PAMAP2 105): four architectures under both protocols with three seeds on all folds, and the 1D-CNN with M1, M2 and M3. None of the runs is degenerate and none failed. The measured training time is 35.1 hours on a laptop with an NVIDIA Quadro P1000.

2. Explanations withdrawn
- The leakage explanation for the 0.9975 UCI-HAR score. It was one fold of a one-epoch CNN. A direct check of all 40 subject-wise folds of UCI-HAR and MHEALTH found no shared windows, subjects or segments and no duplicate windows.
- The PAMAP2 result of 0.0144. PAMAP2 stores dropouts as NaN, the NaN reached the models, and every model predicted one class.
- The permutation pass (0.0844) and the identity-probe value of 0.0. Neither check had a positive control, and the probe was trained only on training subjects. Both were redesigned and rerun on trained models.
- The PAMAP2 p-value of 1.00. This was a placeholder returned by the analysis code for fewer than five non-zero differences. The exact one-sided value for four subjects is 0.0625. The code is fixed and tested.
- The first campaign also used identical seeds for all replicates; the seeds now differ.

3. GPU budget statements
The earlier chapters described the compute plan inconsistently. The campaign was first planned for the laptop CPU (about 142 hours) because a Windows security setting blocked the GPU libraries; it ran on the laptop GPU. Chapters 4, 8 and 9 now state the measured 35.1 hours against the 15 to 40 hour estimate.

4. PAMAP2 scope
Four of the nine PAMAP2 subjects (101, 102, 105 and 108) have all twelve protocol activities with enough windows, so PAMAP2 has four leave-one-subject-out folds. With four subjects the smallest attainable one-sided Wilcoxon p-value is 0.0625, so no PAMAP2 comparison can reach p < 0.05. PAMAP2 is read through effect sizes and intervals.

5. Results in brief (details in Chapters 5 and 7)
- RQ1: the record-wise minus subject-wise macro-F1 gap is positive in all 12 dataset-architecture pairs. It is significant after Holm correction for all four architectures on MHEALTH (11.3 to 21.9 points) and on UCI-HAR (2.3 to 3.4 points). On PAMAP2 it is 44.8 to 50.6 points but not testable at n = 4.
- RQ2: the architectures differ significantly on MHEALTH and UCI-HAR. The 1D-CNN ranks first on all three datasets, and the attention model does not lead, so that part of H2 is not supported.
- RQ3: M1 to M3 were run on the 1D-CNN only. None meets all three pre-specified criteria on any dataset, and the pre-specified condition (two architectures) cannot be met. RQ3 is therefore answered for the CNN only.
- Validation: the reproduction check is inside the 0.85 to 0.98 band for three seeds (accuracy 0.900, 0.928, 0.914). The permutation test on trained models gave 26 passes, 13 failures and 1 invalid outcome. Early stopping on true validation labels explains two failures (UCI-HAR attention, MHEALTH CNN-LSTM); two others (UCI-HAR CNN-LSTM, PAMAP2 CNN fold 3) are not explained, and I report them as open.

6. Two limitations I found while checking the results
- The validation panel is chosen by subject identifier, so some folds share one training set (37 distinct training sets for 44 folds). The folds are valid, but they are not fully independent models, and Chapters 3 to 6 say so.
- Because M1 to M3 were run on one architecture only, Chapter 9 lists running them on the other architectures as the first item of future work.

7. Timeline
All of Chapters 4 to 9 are attached and due on 4 December 2026.

Kind regards,
