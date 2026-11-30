# Iteration log

Each entry records what the agent did, what the executed code actually returned, and what changed as a result. The agent is Claude Code (model Claude Fable 5.2). It ran the code itself, so "result" always refers to real output, which is saved under `results/`. The whole build happened in one working session on 2026-11-29; the git history follows the same order.

## Iteration 1: imputers and numerical checks; a failed check

- **Goal.** Implement the SVD and EM imputers from scratch and prove they are correct before using them on Pima.
- **Agent action.** Wrote `src/imputers.py` and `tests/test_imputers.py`. The checks use synthetic data where the right answer is known: an exactly rank-2 matrix that the SVD imputer must recover, a multivariate normal sample whose mean and covariance EM must recover, and the fact that EM with no missing data must equal the sample mean and 1/n covariance.
- **Result: failure.** The EM checks passed. The low-rank recovery check failed: maximum error 0.364 on a matrix the method should recover almost exactly.
- **Diagnosis.** The agent printed the iteration count and the error distribution instead of loosening the tolerance. The iteration had stopped at its 5,000-iteration cap without converging. The median error was already 1e-6; only 9 entries were off, and the worst sat in a row with just 2 observed entries, which is the identifiability limit for a rank-2 model. With a 50,000 cap the method converged after 43,786 iterations with maximum error 1.6e-5. So the algorithm was right and the stopping rule was hiding non-convergence.
- **Correction.** The imputer now records `converged_` and emits a warning when it hits the cap; the check asserts convergence explicitly; every experiment records iteration counts (`results/tables/e1_convergence.csv`). On Pima all SVD and EM fits converged.
- **Lesson.** A silent iteration cap produces plausible-looking but wrong numbers.

## Iteration 2: E1 exactly as planned; SVD hypothesis in trouble

- **Goal.** Run the reconstruction experiment with the plan's methods: mean, SVD with rank r, EM.
- **Agent action.** Wrote `src/e1_reconstruction.py` with a sweep over rank 1 to 7, raw and standardized scale, plus kNN and EM variants, selected on validation masks.
- **Result.** EM reduced normalized RMSE by 16.4% relative to the mean. The plan's SVD did not: on the raw scale the best rank (r = 1) was worse than the mean, and under MCAR masks it was 61% worse. Standardizing helped, but the best standardized hard-rank SVD (r = 2) gained only 3.6%, and every rank from 3 up was worse than mean imputation.
- **Diagnosis.** Two separate problems. (1) Scale: on raw data the Frobenius objective is dominated by Insulin, whose standard deviation is about 119 against 0.33 for DPF. (2) Overfitting: after standardizing, error rose steadily with rank. A row with Insulin and SkinThickness missing has 6 observed numbers; fitting 3 or more free coefficients to them and extrapolating is noisy, and nothing in hard truncation shrinks the estimate back toward the mean.

## Iteration 3: Soft-Impute; a suspicious tie that turned out to be mathematics

- **Goal.** Fix the overfitting without abandoning the SVD approach.
- **Agent action.** Added soft thresholding of singular values (Soft-Impute, Mazumder, Hastie and Tibshirani 2010, a reference already in the student's plan) to the same imputer class, with the threshold λ swept from 0.05 to 0.8 of the largest singular value. Derived a matching out-of-sample rule and added a check that it agrees with the in-sample completion (gap 4e-10).
- **Result.** Reduction relative to the mean rose from 3.6% to 14.2% on empirical masks and from 3.1% to 13.2% under MCAR.
- **A result that looked like a bug.** The validation error was identical to four decimals for λ = 0.05, 0.10, 0.20 and 0.30. Identical scores across a tuning grid usually mean the parameter is not being used.
- **Diagnosis.** The agent compared the completed matrices directly: they agreed to 3e-8 for those four values and differed by 0.19 standard deviations at λ = 0.40. The reason is structural. The smallest singular value of the standardized data is 0.32 of the largest, so for λ below that no singular value is zeroed, the fitted matrix is Zc − λUVᵀ, and the fixed-point condition becomes (UVᵀ) = 0 on the missing entries, which does not contain λ. This was confirmed numerically (maximum |(UVᵀ)| on missing entries 3.5e-12) and added as a permanent check. In this regime Soft-Impute returns the minimum-nuclear-norm matrix that agrees with the observed entries, at full rank 8.
- **Consequence for the conclusion.** The gain did not come from low rank. It came from shrinkage. The best "low-rank" imputer for Pima is not low rank at all, which is consistent with the singular-value spectrum: two components explain only 51% of the variance.
- **Correction.** Ties within 1e-4 are now broken toward the largest λ (fastest convergence), so the selection is deterministic.

## Iteration 4: an agent suggestion that the data rejected

- **Agent suggestion.** Log-transform Insulin (skewness 2.16) before EM so that the Gaussian assumption holds better.
- **Result.** Worse, not better: validation NRMSE 0.841 with log Insulin and 0.834 with three log-transformed columns, against 0.820 for plain EM.
- **Diagnosis.** The score is RMSE in original units. The value that minimizes squared error is the conditional mean, but exp(conditional mean of log Insulin) is the conditional median, which is smaller for a right-skewed variable. The better-specified model was being scored on a quantity it was no longer estimating.
- **Decision.** Keep plain EM. This is recorded as an AI recommendation that was wrong for the stated metric.

## Iteration 5: E2 to E4, and a correction to how H4 is read

- **Agent action.** Wrote `src/cv_utils.py`, `src/e2_classification.py`, `src/e3_indicators.py`, `src/e4_feature_selection.py`.
- **Result, E2.** AUC spread across the five imputers: 0.0009 for logistic regression and 0.0025 for the SVM. H2 holds with a wide margin.
- **Result, E3.** Indicators changed AUC by −0.002 and accuracy by between −0.003 and +0.004 with mean imputation; every corrected interval contains 0.
- **Result, E4.** With the paper's protocol the mean gain was +0.0052 over 100 splits.
- **Human-judgment point.** The plan's H4 asks whether "the 95% confidence interval includes 0". The ordinary paired interval, (+0.0017, +0.0086), does not include 0, which read literally rejects H4. But the 100 splits reuse the same 768 patients, so they are not independent and that interval is too narrow. With the Nadeau-Bengio correction the interval is (−0.018, +0.028). Under the leak-free protocol even the ordinary interval includes 0. The report presents all of these rather than picking the one that agrees with the hypothesis, and states that the verdict depends on which interval is used.
- **Limitation found.** The paper does not say which eight features it kept, so its feature selection could not be reproduced exactly. Both rule-based versions selected the same set on the full data (Glucose, BMI, Age, NF1 to NF5).

## Things the agent got wrong or could not do

| Issue | How it was caught | Resolution |
|---|---|---|
| Iteration cap silently hid non-convergence in the SVD imputer | the recovery check failed | convergence flag, warning, explicit assertion |
| Proposed log-transform for EM made the reported metric worse | validation masks | dropped; explanation documented |
| First SVD implementation followed the plan literally and overfit | rank sweep | Soft-Impute added |
| A figure label printed "r=aw" instead of the rank | reading the output table | string-parsing bug fixed |
| Could not open the example paper's Fig. 5 to read which features were retained | the PDF renderer was not available on the machine | rule implemented two ways; limitation stated in the report |
| Related-work notes list three sources verified from the abstract only | flagged in `notes/related-work-evidence.md` when the notes were compiled | the report cites them only for what the abstract states |

## Student verification

To be completed by the author before submission:

- [ ] Ran `python run_all.py` on my own machine and confirmed all 7 numerical checks pass.
- [ ] Confirmed the tables in `results/tables/` match the numbers quoted in the report.
- [ ] Read `src/imputers.py` and can explain the E-step, the M-step and the SVD iteration.
- [ ] Reviewed the agent's design decisions listed in `prompts/problem-formulation.md` and agree with them, or noted disagreements here.
