# Problem formulation: what the student specified and what the agent did with it

**AI agent:** Claude Code (Anthropic), model Claude Fable 5.2, running in VS Code with shell access on the author's machine. The course materials name Codex; Claude Code was used instead and that is disclosed here and in the report.

## How the problem reached the agent

The problem was not formulated in a chat prompt. It was formulated by the author in a written research plan dated 2026-10-25, submitted for the plan milestone before any code existed. The agent was pointed at the project folder and read:

- the research plan (research questions Q1-Q4, hypotheses H1-H4, experiments E1-E4, methods, metrics);
- the course project instructions, the AI-agent project requirements and the paper rubric;
- the example paper (Rajendra & Latifi 2021);
- the raw dataset and the author's related-work notes.

The author's instructions in the working session were short. The ones that set the task were:

> "lets take a look at it" (the project folder)

> "doing ai agent track bc timeline is so compressed [...] im apparently submitting a website url"

Two later instructions from the author led to revisions and are recorded as iterations 6 and 7 in `iteration-log.md`:

> "in the md im getting 'The following macros are not allowed: operatorname'"

> "have an agent check the project to see if its good"

The second one mattered most: the independent review it started overturned the first result for E4 and changed the verdict on H1.

So the specification the agent worked from is the plan (`problem/research-plan-2026-10-25.pdf`). It is restated in the required format in `problem/problem-statement.md`. What follows separates what came from the student from what the agent added.

## Specified by the student (in the plan, before any results)

| Item | Student's specification |
|---|---|
| Problem | Compare ways of handling the impossible zeros in the Pima dataset |
| Questions | Q1 reconstruction, Q2 downstream classification, Q3 missing-value indicators, Q4 replication of the example paper's feature-selection gain |
| Hypotheses and thresholds | H1 more than 15% RMSE reduction; H2 AUC spread under 0.02; H3 no significant change; H4 95% CI includes 0 |
| Methods to compare | mean, median, kNN, iterative SVD, EM (maximum likelihood); logistic regression and SVM |
| Experiment designs | E1: mask, impute, RMSE, 20 repeats. E2: 10-fold CV with imputers fit on training folds. E3: indicator features. E4: 100 random 70:30 splits, paired difference, 95% CI |
| Constraint | imputers fit "after folding, not before" |
| Data | the 768-row file from the npradaschnor GitHub mirror |

## Agent's characterization of the problem (before choosing methods)

After reading the plan and the data, the agent characterized the problem as follows.

1. **Two different tasks share one dataset.** E1 is a matrix-completion problem scored by RMSE on numeric entries. E2-E4 are binary classification scored by AUC and accuracy. A method can win the first and make no difference to the second, which is exactly what H1 and H2 together predict.
2. **The data is small and wide in missingness.** 768 rows, 8 features, 652 missing entries concentrated in two columns (Insulin 48.7%, SkinThickness 29.6%). There are only 11 distinct missingness patterns, and three features are never missing.
3. **Ground truth exists only for observed entries.** Reconstruction error can only be measured by hiding values that were recorded, so E1 has to run on the 392 complete rows. That makes the masking mechanism a design decision the plan left open.
4. **The plan left several things unspecified** that change the answer: the SVD rank r, whether to standardize before the SVD, how many neighbours for kNN, how to apply an SVD or EM imputer fit on training rows to unseen test rows, what "RMSE" means across features with different units, and which eight features the example paper kept.

## Decisions the agent made to fill those gaps, with reasons

| Gap | Decision | Reason |
|---|---|---|
| Masking mechanism | Two: MCAR at 20% on the five zero-prone columns, and "empirical" masks that copy real missingness patterns from the full dataset | MCAR is the textbook case; empirical masks hide the same columns in the same combinations as the real data, so they are the closer analogue of the actual problem |
| RMSE across units | Divide each feature's error by that feature's standard deviation, then pool (normalized RMSE); also report per-feature RMSE in original units. After the review: pooled RMSE in original units is reported as well | Otherwise Insulin (SD about 119) would decide the whole comparison. This choice turned out to decide the H1 verdict for EM (16.4% normalized, 14.2% in original units), which the agent did not flag in the first draft |
| Hyper-parameters | Choose on 10 validation masks, report on 20 different masks | Avoids tuning on the numbers that are reported |
| Out-of-sample imputation | SVD: solve the fixed-point equation for a new row with the learned subspace held fixed. EM: conditional mean under the fitted mean and covariance | Required by the "fit on train, apply to test" constraint; both are the natural consequence of each model |
| Statistical test for E2-E4 | Nadeau-Bengio corrected resampled t-test next to the ordinary paired t-test | Folds and random splits share training rows, so the ordinary test is too optimistic |
| Paper's feature selection | First version: implement the paper's stated rule and report the unselected 13-feature model. Corrected version: use the eight features shown in the paper's Fig. 5 as the primary arm | The agent first believed the paper did not give the retained features. That was wrong; see iteration 7 |
| Comparison baselines | Add "zeros kept" and "mean computed on all rows before splitting" to E2 | These are the protocols used in the prior work the report compares against |

These decisions are the agent's proposals. They are listed in the report as such so the reader can tell them apart from the student's pre-specified design.
