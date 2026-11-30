# Model and method selection

The student's plan named the method families to compare. The agent's job was to turn each family into a concrete candidate, say what it assumes about the data, and let executed results decide. Numbers below are from `results/tables/e1_validation_sweep.csv` (normalized RMSE on 10 validation masks that copy real missingness patterns; lower is better; mean imputation scores 0.997).

## Candidate imputers

| Candidate | What it assumes | Why it might fit Pima | Why it might not | Cost | Validation NRMSE |
|---|---|---|---|---|---|
| Mean | nothing; ignores relationships between features | baseline used by the example paper | cannot use Glucose to inform Insulin | trivial | 0.997 |
| Median | same, robust to skew | Insulin is right-skewed | the median is not the RMSE-optimal constant | trivial | 1.022 |
| kNN (standardized, k = 5, 10, 15, 25) | similar patients have similar values; local, non-parametric | no distributional assumption | 392 to 691 rows in 8 dimensions is sparse; small k is noisy | O(n²) distances | 0.891, 0.854, 0.848, **0.845** |
| SVD, hard rank r, raw scale (plan as written) | the raw matrix is close to rank r | simplest reading of the plan | Insulin's scale dominates the least-squares objective | one SVD per iteration | best 0.985 at r = 1; worse than the mean for every r ≥ 2 |
| SVD, hard rank r, standardized | standardized matrix is close to rank r | removes the scale problem | no shrinkage, so a rank-r fit to a row with 3 to 5 observed entries overfits | same | best 0.936 at r = 2; worse than the mean for r ≥ 3 |
| SVD Soft-Impute (standardized) | low nuclear norm rather than low rank | shrinks instead of truncating; from Mazumder et al. (2010), already in the plan's references | adds a tuning parameter | same | **0.852** for every λ ≤ 0.3·σ₁ |
| EM, Gaussian, raw scale | rows are multivariate normal; missing at random | uses all pairwise linear relationships with the right weights; no tuning parameter | Insulin and DPF are visibly non-normal | Cholesky per pattern per iteration; 11 patterns | **0.820** |
| EM with log Insulin | log Insulin is closer to normal | skewness 2.16 raw, near 0 after log | exp of a conditional mean is a conditional median, which is biased low for RMSE | same | 0.841 |
| EM with log Insulin, DPF, Age | as above for three skewed columns | same | same | same | 0.834 |

## Selection, and what the evidence overruled

- **EM, raw scale** was selected among the EM variants. The agent proposed the log transforms expecting them to help because they make the Gaussian assumption more reasonable. The validation masks said otherwise: both log variants were worse. The explanation is in the table: the score is RMSE in original units, and back-transforming a mean on the log scale gives a value that is too small on average. The transform was dropped.
- **Soft-Impute** was selected among the SVD variants. This was not in the first implementation. The first pass implemented the plan literally (hard rank-r truncation) and it barely beat the mean. The agent diagnosed overfitting from the rank sweep and added soft thresholding. See iteration 3 in `iteration-log.md`.
- **k = 25** was selected for kNN. The baselines were tuned on the same validation masks as the proposed methods so the comparison is fair.
- Selections were made on the empirical-pattern masks only, then frozen. The same frozen configurations were used for MCAR masks in E1 and for the classification experiments E2 and E3.

## Candidate classifiers

The plan fixed these: logistic regression and a support vector machine. The agent's concrete choices were logistic regression with scikit-learn's default L2 penalty (C = 1) and an RBF-kernel SVM (C = 1, gamma = "scale"), both after standardizing features on the training fold. They were deliberately not tuned. The question in E2 is whether the imputer matters, and tuning each classifier separately for each imputer would add a second source of variation and a second way to overfit a 768-row dataset.

Logistic regression is the model used by the example paper, so it is the one that supports a like-for-like comparison. The SVM is the non-linear check: if an imputer distorted the joint distribution in a way a linear model cannot see, the RBF SVM would be more likely to show it.

## Is the agent's selection defensible? Points for the student to check

- The choice of normalized RMSE decides how features are weighted against each other. Per-feature RMSE in original units is in `results/tables/e1_per_feature_rmse.csv` so the conclusion can be checked feature by feature. The independent review checked this point: on pooled RMSE in original units (`results/tables/e1_raw_rmse_summary.csv`) the ranking of methods is unchanged but EM's gain is 14.2%, below the 15% threshold of H1.
- The hard-rank SVD scores in the table for rank 3 and above (rank 2 and above on the raw scale) are values at the 2,000-iteration cap, not converged values. The review reran nine of them to convergence and found equal or larger error.
- Hyper-parameters were chosen on complete rows only. The 376 incomplete rows may behave differently; the exploratory analysis shows Insulin is missing more often for older women with more pregnancies.
- EM beating Soft-Impute is consistent with the singular-value spectrum (`results/tables/eda_singular_values.csv`): two components carry only 51% of the variance, so the low-rank assumption is weak for this dataset while the Gaussian model uses the full covariance.
