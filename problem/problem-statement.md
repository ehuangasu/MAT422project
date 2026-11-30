# Problem statement

This is the specification the AI agent was given. It is the author's research plan of 2026-10-25, restated in the format the project requires. The research questions, hypotheses and experiment designs are the author's; they were fixed before any code was written or any result was seen.

## Problem

The Pima Indians Diabetes dataset is one of the most reused benchmarks in applied machine learning. It has no values marked as missing, but 652 entries across five clinical measurements are recorded as 0, which is physiologically impossible (a BMI or a blood pressure of zero). Published studies handle these zeros in different ways: some keep them, some replace them with the column mean or median, and many do so on the whole dataset before splitting it into training and test sets.

**Question.** Does a more principled imputation method (low-rank SVD completion, or maximum-likelihood estimation with the EM algorithm) reconstruct the missing values better than mean imputation, and does that matter for predicting diabetes?

## Type of task

Two linked quantitative tasks:

1. **Matrix completion / estimation**: reconstruct hidden numeric entries. Metric: RMSE.
2. **Binary classification**: predict the diabetes outcome. Metrics: AUC and accuracy.

The goal is explanation and method comparison, not building the best possible classifier.

## Data

- Source: National Institute of Diabetes and Digestive and Kidney Diseases; file obtained from <https://github.com/npradaschnor/Pima-Indians-Diabetes-Dataset>. Stored at `data/raw/pima-indians-diabetes.csv` (no header row).
- 768 women of Pima heritage aged 21 or older; 268 with diabetes, 500 without.

| Variable | Unit | Impossible zeros |
|---|---|---|
| Pregnancies | count | none (0 is valid) |
| Glucose | mg/dL, 2-hour oral glucose tolerance test | 5 |
| BloodPressure | mm Hg, diastolic | 35 |
| SkinThickness | mm, triceps skin fold | 227 |
| Insulin | µU/mL, 2-hour serum insulin | 374 |
| BMI | kg/m² | 11 |
| DPF | diabetes pedigree function (unitless) | none |
| Age | years | none |
| Outcome (target) | 1 = diabetes | n/a |

Only 392 of 768 rows have no impossible zero.

## Research questions and hypotheses

| | Question | Hypothesis (fixed in advance) |
|---|---|---|
| Q1 / H1 | When values are hidden on purpose, do SVD and EM reconstruct them better than mean imputation? | SVD and EM reduce RMSE by more than 15% relative to mean imputation, averaged over repeated random masks. |
| Q2 / H2 | Does the imputer change classification performance? | Test AUC of logistic regression and SVM differs by less than 0.02 across mean, median, kNN, SVD and EM under 10-fold cross-validation. |
| Q3 / H3 | Do missing-value indicator features help? | Adding an indicator per imputed column does not significantly change accuracy or AUC. |
| Q4 / H4 | Is the feature-selection gain in Rajendra & Latifi (2021), accuracy 0.740 to 0.753, real? | Over 100 random 70:30 splits the 95% confidence interval of the paired accuracy difference includes 0. |

## Assumptions and conditions

- A zero in Glucose, BloodPressure, SkinThickness, Insulin or BMI means "not recorded". A zero in Pregnancies is a real value.
- Reconstruction can only be scored where the truth is known, so E1 hides values in the 392 complete rows. This assumes complete rows resemble incomplete ones; the report checks this assumption and discusses where it fails.
- The EM imputer assumes rows are multivariate normal and values are missing at random given the observed values.
- The SVD imputer assumes the standardized data matrix is approximately low rank.

## Constraints

- No data leakage: imputers, scalers and any feature selection are fit on training folds only. Protocols that leak are run only as labelled comparisons with prior work.
- Hyper-parameters are chosen on masks that are not used for the reported numbers.
- Python with numpy, scipy, pandas, scikit-learn and matplotlib only; the SVD and EM imputers are implemented from scratch so the mathematics is explicit.
- Everything must rerun from one command with fixed random seeds.

## Success criteria

The project succeeds if each hypothesis receives a clear, quantitative verdict backed by executed results: an effect size, an uncertainty interval, and a statement of whether the pre-registered threshold was met. A hypothesis being rejected counts as a result, not a failure.
