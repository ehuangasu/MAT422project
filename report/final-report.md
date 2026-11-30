# How Much Does Zero-Handling Matter? Mean, kNN, SVD and EM Imputation on the Pima Indians Diabetes Dataset

**Edwin Huang**

MAT 422: Mathematical Methods in Data Science, Arizona State University, Fall 2026

**Project track:** AI-assisted modeling project. The AI agent was Claude Code (Anthropic, model Claude Fable 5.2). What the agent did and what the author did are stated in Sections 3.8, 4.8 and 8.

**Repository:** <https://github.com/ehuangasu/MAT422project>. Every number in this report is produced by `python run_all.py` and stored under `results/`.

---

## Abstract

The Pima Indians Diabetes dataset contains 652 physiologically impossible zeros in five clinical measurements; only 392 of its 768 rows are complete. Published studies treat these zeros inconsistently, and usually fill them before splitting the data. This study asks two questions that are often conflated: which method reconstructs the missing values best, and whether that matters for predicting diabetes. Seven imputers are compared: mean, median, k-nearest neighbours, iterative SVD with hard rank truncation on raw and on standardized data, SVD with soft thresholding (Soft-Impute), and a multivariate Gaussian model fit by maximum likelihood with the EM algorithm. The SVD and EM imputers are implemented from scratch and checked against known properties.

Four hypotheses were fixed before any code was written. (H1) When recorded values are hidden on purpose, EM reduces normalized RMSE by 16.4% relative to mean imputation (95% CI 15.6 to 17.3) and clears the 15% threshold; SVD does not: plain rank-truncated SVD gains 3.6%, and Soft-Impute gains 14.2% (13.5 to 14.9). (H2) Reconstruction quality does not carry over to classification: across mean, median, kNN, SVD and EM, cross-validated test AUC varies by 0.0009 for logistic regression and 0.0025 for an RBF support vector machine, far inside the 0.02 threshold. (H3) Missing-value indicator features change AUC and accuracy by less than half a percentage point, with every corrected confidence interval containing zero. (H4) The feature-selection gain reported by Rajendra and Latifi (2021), 0.7403 to 0.7532 on one split, corresponds to three test patients; over 100 random splits the average gain is 0.0052 under their protocol and 0.0025 without leakage, a third of the splits show a loss, and the verdict on statistical significance depends on whether the dependence between splits is accounted for.

A methodological finding emerged along the way. On this dataset the best SVD-based imputer is not low rank: for every shrinkage level below the smallest singular value, Soft-Impute returns the same full-rank, minimum-nuclear-norm completion. The gain comes from shrinkage, not from rank reduction, which is consistent with a singular-value spectrum in which two components explain only 51% of the variance.

---

## How this report maps to the two sets of course requirements

The Canvas instructions prescribe a ten-section paper; the AI-agent track prescribes an eleven-item report. This document follows the paper structure and covers every AI-track item in the place shown.

| AI-agent track item | Where it is covered |
|---|---|
| 1. Problem and context | Section 1 |
| 2. Objectives, data, assumptions, conditions, constraints | Sections 1.2, 3.1, 4.1 and `problem/problem-statement.md` |
| 3. Software, interface, repository structure | Section 3.8, `software-info.md`, `README.md` |
| 4. AI-agent workflow and representative prompts | Section 3.8, `prompts/` |
| 5. Candidate methods and selection rationale | Sections 3.2 to 3.5, 4.2 and `prompts/model-selection.md` |
| 6. Mathematical and statistical methods | Section 3 |
| 7. Implementation and execution | Sections 3.8 and 4.2 |
| 8. Model comparison, validation, iteration | Sections 4.2 to 4.6 and 5 |
| 9. Final results and interpretation | Sections 4.7 and 5 |
| 10. Limitations, AI errors, human corrections | Section 4.8 |
| 11. Conclusions and future improvements | Section 6 |

---

## 1. Introduction

### 1.1 Background

Type 2 diabetes is usually diagnosed from blood glucose, but risk models built from routine measurements (body mass index, blood pressure, age, family history) are useful for screening, and the Pima Indians Diabetes dataset has been the standard small benchmark for such models since Smith et al. (1988) used it to evaluate the ADAP learning algorithm. It records eight measurements for 768 women of Pima heritage aged 21 or older, together with whether each developed diabetes within five years. It is distributed with the UCI and Kaggle repositories, appears in hundreds of papers and tutorials, and is the dataset of the example paper for this course (Rajendra and Latifi, 2021).

The dataset has a well-known defect. It has no entries marked as missing, but five of its columns contain zeros that cannot be real: a plasma glucose of 0 mg/dL, a diastolic blood pressure of 0 mm Hg, a skin-fold thickness of 0 mm, a serum insulin of 0 µU/mL, or a body mass index of 0 kg/m². These are missing values written as zero. They are not rare. Insulin is zero in 374 rows (48.7%) and skin thickness in 227 rows (29.6%); in total 652 entries are affected and only 392 rows (51.0%) are complete.

What a study does with these zeros is a modelling decision, and the literature does not agree on it. Some papers keep the zeros as if they were measurements. Some replace them with the column mean or median. Some delete the affected rows and lose half the data. Most of those that impute do so on the full dataset before dividing it into training and test sets, so that information from the test rows enters the preprocessing. Because Pima is small, differences in reported accuracy between papers are often one or two percentage points, which is the same order of magnitude as the effect these choices could have. It is therefore worth knowing how much they actually matter.

### 1.2 Objective

The objective is to compare methods of imputation on the Pima dataset on two separate criteria:

1. **Reconstruction.** How close are the imputed values to the true ones? This is a matrix-completion problem, measured by root mean squared error (RMSE) on entries whose true value is known.
2. **Prediction.** Does the choice of imputer change how well a classifier predicts diabetes? This is a binary classification problem, measured by the area under the ROC curve (AUC) and accuracy on held-out data.

The methods are chosen to connect directly to the mathematics of MAT 422. Low-rank approximation by the singular value decomposition (course Section 1.4) gives an imputer based on linear algebra. Maximum likelihood estimation (Section 2.4) for a multivariate normal model with incomplete data gives an imputer based on probability, computed with the expectation-maximization (EM) algorithm. The downstream classifiers are logistic regression (Section 3.4) and the support vector machine (Section 3.6).

### 1.3 Research questions and hypotheses

The questions and hypotheses below were written in the research plan of 25 October 2026, before any code existed. Each hypothesis has a numerical threshold so that it can fail.

| | Research question | Hypothesis |
|---|---|---|
| **Q1 / H1** | When values are hidden on purpose, do SVD and EM imputation reconstruct them better than mean imputation? | SVD and EM reduce RMSE by more than 15% relative to mean imputation, averaged over repeated random masks. |
| **Q2 / H2** | Does using SVD or EM imputation improve diabetes classification? | No. Test AUC for logistic regression and SVM differs by less than 0.02 across mean, median, kNN, SVD and EM under 10-fold cross-validation with imputers fit inside the folds. |
| **Q3 / H3** | Does adding a feature that marks which values were imputed improve prediction? | No. Indicator features do not significantly change accuracy or AUC under 10-fold cross-validation. |
| **Q4 / H4** | Does the feature-selection gain reported in the example paper (accuracy 0.740 to 0.753) hold over many 70:30 splits? | No. Over 100 random splits, the 95% confidence interval of the paired accuracy difference includes zero. |

The reasoning behind the hypotheses was as follows. For H1, missing values such as insulin are correlated with observed values such as glucose, so a method that uses those relationships should beat a constant. For H2, an imputed insulin value that was computed from glucose contains no information that glucose did not already give the classifier. For H3, five extra features on a 768-row dataset are more likely to add variance than signal. For H4, a gain of 1.3 percentage points on 231 test patients is three patients, which is plausibly noise.

### 1.4 Significance and contributions

Pima results are compared across papers as though preprocessing were a detail. This study quantifies that detail. Its contributions are:

- a controlled comparison of seven imputers on Pima with all fitting done inside cross-validation folds, including two (Gaussian EM and Soft-Impute) that, to our knowledge, have not been evaluated against simple baselines on this dataset under that protocol;
- from-scratch implementations of the SVD and EM imputers with out-of-sample rules, verified against known mathematical properties;
- a demonstration, with a short proof, that Soft-Impute on this dataset is independent of its tuning parameter over a wide range and is not low rank;
- a replication of the example paper's feature-selection result over 100 splits;
- a complete, reproducible record of how an AI coding agent was used, including where it was wrong.

---

## 2. Related work

### 2.1 How studies of the Pima dataset handle the zeros

The example paper for this project, Rajendra and Latifi (2021), applies logistic regression and ensemble methods to Pima and to a second dataset from Vanderbilt. For preprocessing it states that zero values in the predictors "need to be replaced with the mean values of the column". The replacement is described before the 70:30 split, so the means are computed from all 768 rows. On one split it reports logistic-regression accuracy of 0.7403, rising to 0.7532 after creating five binary features and keeping eight features chosen from a correlation heat map, and to 0.7783 with a max-voting ensemble. No repeated splits, confidence intervals or random seeds are reported.

The studies that paper cites show how varied practice is. Olaniyi and Khashman (2014) train a neural network on Pima and keep the zeros as real values; only min-max normalization is applied, and zeros are visible in their data tables. They use a single split of 500 training and 268 test rows and report 82% accuracy. Sisodia and Sisodia (2018) compare decision tree, SVM and naive Bayes classifiers on Pima and report 76.30% accuracy for naive Bayes; their handling of zeros could not be established from the abstract. Mujumdar and Vaidehi (2019) report 96% accuracy for logistic regression, but on a different 800-record dataset with different attributes; for Pima they report 76% for logistic regression and 77% for their best model, and say only that missing values were imputed for some attributes, without naming the method. Joshi and Chawan (2018) report SVM accuracy near 0.79 and logistic regression at 0.78 without naming the dataset or describing preprocessing.

Three patterns are visible. Evaluation is almost always a single split or a single cross-validation, without a measure of uncertainty. Preprocessing is frequently underspecified. And where imputation is described, it happens before the data is split.

### 2.2 Imputation studies on Pima

Imputation on Pima has been studied directly, so this project does not claim to be the first. Maniruzzaman et al. (2018) examine the role of missing values and outliers in diabetes classification, replacing missing values by the median or by a group median and evaluating ten classifiers under several cross-validation protocols. Jain, Shukla and Khare (2024) compare mean, median, kNN and MICE imputation with four classifiers on Pima. Joel, Doorsamy and Paul (2025) compare seven imputers, including MissForest and MICE, by RMSE and MAE at injected missingness rates of 10 to 25%. The last two were available to us as abstracts only and are cited only for what their abstracts state.

### 2.3 Methods

The theory of missing data used here follows Rubin (1976) and Little and Rubin (2019), who distinguish data that are missing completely at random (MCAR), missing at random given the observed values (MAR), and missing not at random (MNAR). The EM algorithm was introduced in general form by Dempster, Laird and Rubin (1977), who also treat the multivariate normal case with incomplete data that is used in this study.

Imputation by singular value decomposition was introduced to applied data analysis by Troyanskaya et al. (2001) for DNA microarrays. That paper compared an iterative SVD imputer, a kNN imputer and row averages, and found kNN more robust than SVD, with both better than the average. Matrix completion by nuclear-norm minimization was put on a theoretical footing by Candès and Recht (2009); Cai, Candès and Shen (2010) gave a singular-value thresholding algorithm for it, and Mazumder, Hastie and Tibshirani (2010) proposed Soft-Impute, which replaces hard rank truncation with soft thresholding of singular values. The optimality of the truncated SVD as a low-rank approximation is the Eckart-Young theorem (Eckart and Young, 1936), covered in Section 1.4 of the course text (Ren and Wang, 2023).

For comparing learning algorithms on resampled data, Nadeau and Bengio (2003) showed that the ordinary t-test on scores from overlapping training sets is too optimistic and proposed a variance correction; Bouckaert and Frank (2004) recommended it for repeated cross-validation.

### 2.4 The gap this study addresses

Within the sources we could verify, we did not find a study on Pima that (a) evaluates Gaussian EM or low-rank/Soft-Impute completion against simple baselines, (b) fits every imputer inside cross-validation folds, (c) measures reconstruction error and downstream classification in the same study, and (d) reports uncertainty for both. This is a statement about what we found, not a proof that no such study exists. A second gap is specific to the example paper: its headline feature-selection gain has not, to our knowledge, been tested over more than one split.

---

## 3. Proposed methodology

### 3.1 Notation, data matrix and missing-data mechanisms

Let $X$ be the $n \times p$ data matrix with $n = 768$ rows and $p = 8$ features, and let $\Omega$ be the set of index pairs $(i, j)$ whose entry is observed. For row $i$ write $O_i$ for its observed coordinates and $M_i$ for its missing ones. $P_\Omega$ is the projection that keeps observed entries and sets the others to zero, and $P_\Omega^\perp$ keeps only the missing entries.

Following Rubin (1976), let $R$ be the matrix of missingness indicators. The data are **MCAR** if $R$ is independent of $X$; **MAR** if the distribution of $R$ depends only on the observed part of $X$; and **MNAR** if it depends on the unobserved values themselves. The distinction matters because both likelihood-based imputation and the masking experiment are valid under MAR but not under MNAR. Section 4.1 examines which is plausible here.

### 3.2 Baselines: mean, median and k-nearest neighbours

**Mean imputation** replaces every missing entry of column $j$ by the mean $\bar{x}_j$ of the observed entries. The mean is the constant that minimizes squared error, so it is the best imputer that ignores all other features. It has two known side effects. If a fraction $m$ of a column is missing, the filled column's variance is multiplied by about $(1 - m)$, and under MCAR its correlation with a fully observed feature $z$ is attenuated:

```math
\operatorname{corr}(x^{\text{imp}}, z) = \sqrt{1 - m}\;\operatorname{corr}(x, z).
```

For insulin $m = 0.487$, so the standard deviation shrinks by 28% and the glucose-insulin correlation of 0.58 becomes about 0.42 in the filled data.

**Median imputation** uses the column median, which minimizes absolute rather than squared error. For a right-skewed variable the median is below the mean, so it is expected to do slightly worse on RMSE.

**k-nearest-neighbour imputation** fills a missing entry of row $i$ with the average of that feature over the $k$ rows nearest to row $i$ that have it observed. Distance is Euclidean over the coordinates that both rows have observed, rescaled for the number of coordinates used:

```math
d(x_i, x_l) = \sqrt{\frac{p}{|O_i \cap O_l|} \sum_{j \in O_i \cap O_l} (x_{ij} - x_{lj})^2 }.
```

Features are standardized first so that no feature dominates the distance. kNN makes no distributional assumption but needs enough close neighbours; $k$ was tuned over 5, 10, 15 and 25.

### 3.3 SVD imputation

#### Low-rank approximation

Every real $n \times p$ matrix has a singular value decomposition $Z = U \Sigma V^\top$ with orthonormal columns in $U$ and $V$ and singular values $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$. The Eckart-Young theorem states that the truncation $Z_r = \sum_{k \le r} \sigma_k u_k v_k^\top$ is the best rank-$r$ approximation in the Frobenius norm:

```math
Z_r = \arg\min_{\operatorname{rank}(B) \le r} \lVert Z - B \rVert_F , \qquad \lVert Z - Z_r \rVert_F^2 = \sum_{k > r} \sigma_k^2 .
```

If patients' measurements were driven by a few underlying factors, the data matrix would be close to low rank and a low-rank fit to the observed entries would predict the missing ones.

#### Hard-impute (the plan's algorithm)

With missing data the SVD cannot be computed directly. The iterative algorithm in the plan is:

1. Fill the missing entries with column means to get $Z^{(0)}$.
2. Compute the rank-$r$ truncated SVD $Z^{(t)}_r$ of the current filled matrix.
3. Keep the observed entries and replace the missing ones: $Z^{(t+1)} = P_\Omega(Z) + P_\Omega^\perp(Z^{(t)}_r)$.
4. Repeat until the relative change $\lVert Z^{(t+1)} - Z^{(t)} \rVert_F / \lVert Z^{(t)} \rVert_F$ falls below $10^{-7}$.

Each step solves a least-squares problem exactly by Eckart-Young and then imposes the data constraint, so the observed-entry misfit $\lVert P_\Omega(Z - B) \rVert_F^2$ never increases. The problem is not convex because the set of rank-$r$ matrices is not convex, and the algorithm can converge slowly; Section 4.8 describes a case where a cap on iterations hid this.

Two variants were run. **Raw scale** applies the algorithm to the data as recorded, which is the literal reading of the plan. **Standardized** first subtracts each column's observed mean and divides by its observed standard deviation. The Frobenius norm adds squared errors across columns, so on the raw scale it is dominated by whichever column has the largest numbers; here that is insulin, with a standard deviation near 119 against 0.33 for the pedigree function.

#### Soft-Impute

Hard truncation keeps the leading $r$ singular values at full size and discards the rest. Soft-Impute (Mazumder et al., 2010) instead shrinks all of them. It solves the convex problem

```math
\min_{B} \; \tfrac{1}{2} \lVert P_\Omega(Z - B) \rVert_F^2 + \lambda \lVert B \rVert_{\ast} ,
```

where the nuclear norm $\lVert B \rVert_{\ast}$ is the sum of the singular values of $B$. The nuclear norm is to rank what the absolute value is to the number of non-zero coefficients in the lasso: a convex penalty that encourages small singular values to be exactly zero. The iteration has the same shape as hard-impute, with step 2 replaced by the soft-thresholding operator

```math
S_\lambda(Z) = U \operatorname{diag}\big( (\sigma_k - \lambda)_+ \big) V^\top , \qquad Z^{(t+1)} = P_\Omega(Z) + P_\Omega^\perp\big( S_\lambda(Z^{(t)}) \big).
```

In the experiments $\lambda$ is expressed as a fraction of the largest singular value $\sigma_1$ of the mean-filled matrix and swept from 0.05 to 0.8.

#### A property of Soft-Impute that the experiments exposed

**Proposition.** Let $Z_c$ be a fixed point of the Soft-Impute iteration and suppose $\lambda$ is smaller than the smallest singular value of $Z_c$ (so $Z_c$ has full column rank). Then $Z_c$ does not depend on $\lambda$, and it is the matrix of smallest nuclear norm among all matrices that agree with $Z$ on the observed entries.

*Proof.* Write $Z_c = U \Sigma V^\top$. Since every $\sigma_k > \lambda$, no singular value is set to zero and

```math
S_\lambda(Z_c) = U (\Sigma - \lambda I) V^\top = Z_c - \lambda\, U V^\top .
```

The fixed-point condition is $P_\Omega^\perp(Z_c) = P_\Omega^\perp(S_\lambda(Z_c))$, which becomes $\lambda P_\Omega^\perp(U V^\top) = 0$, that is,

```math
P_\Omega^\perp\big( U V^\top \big) = 0 .
```

This condition does not contain $\lambda$. For a matrix of full column rank the nuclear norm is differentiable with gradient $U V^\top$, so the condition says that the gradient of $\lVert B \rVert_{\ast}$ vanishes in every direction that changes only missing entries. That is the first-order optimality condition of the convex problem of minimizing $\lVert B \rVert_{\ast}$ subject to $P_\Omega(B) = P_\Omega(Z)$, and for a convex problem the first-order condition is sufficient. $\blacksquare$

The practical meaning is that below a threshold the tuning parameter has no effect and the completion is full rank. Whether that regime applies depends on the data, and for Pima it does (Section 4.2).

#### Imputing rows that were not used for fitting

Cross-validation requires fitting the imputer on training rows and applying it to test rows. At a fixed point the fitted matrix can be written as $S(Z_c) = Z_c A$ with

```math
A = V \operatorname{diag}(d_k / \sigma_k) V^\top ,
```

where $d_k$ are the shrunken singular values ($d_k = \sigma_k$ or 0 for hard truncation, $d_k = \max(\sigma_k - \lambda, 0)$ for Soft-Impute). A new row $z$ with observed part $z_O$ and missing part $z_M$ is completed by requiring the same fixed-point relation $z_M = (zA)_M$ with $A$ held fixed, which gives the linear system

```math
(I - A_{MM})\, z_M = A_{MO}\, z_O .
```

For hard truncation this is the least-squares projection of the observed coordinates onto the learned $r$-dimensional row space. Applying this rule to the training rows reproduces the training completion, which is one of the numerical checks in Section 3.7.

### 3.4 Maximum-likelihood imputation with the EM algorithm

#### Model

Assume the rows are independent draws from a multivariate normal distribution, $x_i \sim N(\mu, \Sigma)$, and that values are missing at random. If all data were observed, the maximum likelihood estimates would be the sample mean and the sample covariance with divisor $n$ (course Section 2.4). With missing entries, each row contributes the likelihood of its observed part only, which is the marginal normal density $N(\mu_{O_i}, \Sigma_{O_i O_i})$, and the observed-data log-likelihood is

```math
\ell(\mu, \Sigma) = -\tfrac{1}{2} \sum_{i=1}^{n} \Big[ |O_i| \log 2\pi + \log\det \Sigma_{O_i O_i} + (x_{i,O_i} - \mu_{O_i})^\top \Sigma_{O_i O_i}^{-1} (x_{i,O_i} - \mu_{O_i}) \Big].
```

Setting its gradient to zero does not give a closed form, because different rows involve different sub-blocks of $\Sigma$. The EM algorithm maximizes it by alternating two steps that each have a closed form.

#### E-step

Given current estimates $(\mu, \Sigma)$, the missing part of a row conditional on its observed part is again normal. Dropping the row index,

```math
\mathbb{E}[x_M \mid x_O] = \mu_M + \Sigma_{MO} \Sigma_{OO}^{-1} (x_O - \mu_O) , \qquad \operatorname{Cov}[x_M \mid x_O] = \Sigma_{MM} - \Sigma_{MO} \Sigma_{OO}^{-1} \Sigma_{OM} .
```

The conditional mean is the imputed value $\hat{x}_M$. The matrix $\Sigma_{MO} \Sigma_{OO}^{-1}$ is the matrix of population least-squares regression coefficients of the missing features on the observed ones, so EM imputation is linear regression of each missing value on whatever happens to be observed in that row, with all the regressions derived from one consistent covariance matrix. This is the link to least squares (course Section 1.3): the conditional mean is the predictor with the smallest mean squared error among all functions of $x_O$.

#### M-step

The complete-data sufficient statistics are $\sum_i x_i$ and $\sum_i x_i x_i^\top$. Their conditional expectations are obtained from the completed rows $\hat{x}_i$ plus a correction for the uncertainty of the imputed entries:

```math
\mu^{\text{new}} = \frac{1}{n} \sum_i \hat{x}_i , \qquad \Sigma^{\text{new}} = \frac{1}{n} \sum_i \Big[ (\hat{x}_i - \mu^{\text{new}})(\hat{x}_i - \mu^{\text{new}})^\top + C_i \Big],
```

where $C_i$ is zero except for the block of missing coordinates, which holds $\operatorname{Cov}[x_{M_i} \mid x_{O_i}]$. The correction is essential. Without it the algorithm would treat imputed values as if they were data, and the estimated variances would shrink at every iteration.

#### Convergence

By Jensen's inequality each EM iteration cannot decrease $\ell(\mu, \Sigma)$ (Dempster et al., 1977). The implementation computes $\ell$ at every iteration from the Cholesky factors it already needs and stops when the relative change falls below $10^{-8}$. Monotonicity is checked numerically. Rows are grouped by missingness pattern, of which Pima has only 11, so each iteration requires at most 11 small Cholesky factorizations.

A variant that log-transforms right-skewed columns before fitting was also tested (Section 4.2).

### 3.5 Classifiers

**Logistic regression** models $P(y = 1 \mid x) = \sigma(w^\top x + b)$ with $\sigma(t) = 1 / (1 + e^{-t})$ and chooses the parameters by maximizing the Bernoulli log-likelihood, here with a ridge penalty:

```math
\min_{w, b} \; \tfrac{1}{2} \lVert w \rVert^2 + C \sum_{i} \Big[ \log\big(1 + e^{w^\top x_i + b}\big) - y_i (w^\top x_i + b) \Big].
```

The objective is convex, its gradient with respect to $w$ is $w + C \sum_i (\sigma(w^\top x_i + b) - y_i) x_i$, and it is minimized numerically (course Sections 3.3 and 3.4).

**The support vector machine** with labels coded as $y_i = -1$ or $y_i = +1$ solves the soft-margin problem

```math
\min_{w, b} \; \tfrac{1}{2} \lVert w \rVert^2 + C \sum_i \max\big(0,\; 1 - y_i (w^\top \phi(x_i) + b)\big),
```

where $\phi$ is the feature map of the radial basis function kernel $k(x, x') = \exp(-\gamma \lVert x - x' \rVert^2)$ (course Section 3.6). It is the non-linear check on the linear model.

Both use $C = 1$ and standardized inputs and are deliberately not tuned. The question is whether the imputer matters; tuning each classifier for each imputer would add a second source of variation on a dataset of 768 rows.

### 3.6 Evaluation metrics and statistical tests

**Normalized RMSE.** Reconstruction error is computed over the hidden entries $H$ after dividing each feature's error by that feature's standard deviation $s_j$ in the complete rows:

```math
\text{NRMSE} = \sqrt{ \frac{1}{|H|} \sum_{(i,j) \in H} \left( \frac{\hat{x}_{ij} - x_{ij}}{s_j} \right)^2 } .
```

A value of 1 means the error is as large as the feature's own spread, which is what mean imputation achieves in expectation. Without the normalization insulin would decide the comparison. Per-feature RMSE in original units is also reported.

**AUC and accuracy.** AUC is the probability that a randomly chosen diabetic patient receives a higher score than a randomly chosen non-diabetic one; it does not depend on a decision threshold. Accuracy is reported because it is what the literature reports.

**Leak-free cross-validation.** Data are divided by stratified 10-fold cross-validation, repeated 10 times with different shuffles, for 100 train/test pairs. Within each pair the imputer, the standardizer and the classifier are fit on the 691 or 692 training rows only and then applied to the held-out rows.

**Corrected resampled t-test.** Let $d_1, \dots, d_k$ be paired differences in a metric between two pipelines over $k$ train/test pairs, with mean $\bar{d}$ and sample variance $s_d^2$. The ordinary paired t-test uses the standard error $s_d / \sqrt{k}$, which assumes independent differences. They are not independent: any two training sets share most of their rows. Nadeau and Bengio (2003) correct the standard error to

```math
\operatorname{se}_{\text{corr}} = s_d \sqrt{ \frac{1}{k} + \frac{n_{\text{test}}}{n_{\text{train}}} } .
```

With $k = 100$ and 10-fold splits the correction multiplies the standard error by about 3.5; for 70:30 splits, by about 6.6. Both the ordinary and the corrected intervals are reported throughout.

### 3.7 Verification of the implementations

Before the imputers were used on Pima they were tested on synthetic data with known answers (`tests/test_imputers.py`; output in `results/logs/00_checks.txt`).

| Check | Result |
|---|---|
| Hard-impute recovers an exactly rank-2 matrix with 20% of entries hidden | converged; maximum error $1.6 \times 10^{-5}$ |
| Hard-impute: out-of-sample rule applied to training rows equals the training completion | maximum gap $1.4 \times 10^{-6}$ |
| Soft-Impute: same consistency check | maximum gap $4.4 \times 10^{-10}$ |
| Soft-Impute: two values of $\lambda$ below the smallest singular value give the same completion; $U V^\top$ vanishes on missing entries | completions differ by $2 \times 10^{-10}$; residual $3 \times 10^{-12}$ |
| EM with no missing data returns the sample mean and $1/n$ covariance | exact to machine precision |
| EM on 5,000 normal rows with 30% hidden recovers $\mu$ and $\Sigma$; log-likelihood never decreases | 17 iterations; maximum error in $\mu$ 0.026; relative error in $\Sigma$ 0.019 |
| No imputer changes an observed entry or returns a missing value | holds exactly for all imputers |

### 3.8 Software, computational workflow and use of the AI agent

**Software.** Python 3.13 with numpy, scipy, pandas, scikit-learn and matplotlib (versions in `requirements.txt`). Python was chosen because it provides the linear-algebra routines needed to write the imputers by hand, well-tested classifiers and cross-validation utilities, and plotting, in one scripted workflow. The SVD imputer, the EM imputer and the corrected t-test were written for this project; mean, median and kNN imputation, the classifiers and the splitting utilities come from scikit-learn (Pedregosa et al., 2011).

**Interface.** Native scripting with structured file exchange. Each experiment is a script that reads the raw CSV and writes CSV tables, JSON metrics, PNG figures and a text log under `results/`. One command, `python run_all.py`, reruns everything with fixed random seeds.

**AI agent workflow.** The AI agent was Claude Code (Anthropic) running the model Claude Fable 5.2, with access to a shell on the author's machine. The course materials name Codex; a different agent was used and this is disclosed. The loop was the one the project framework describes:

```text
research plan (questions, hypotheses, experiment designs: the author's)
   -> agent characterizes the problem and proposes concrete methods
   -> agent writes Python scripts and numerical checks
   -> agent runs them and reads the tables, metrics and logs they write
   -> agent diagnoses failures and surprising results, revises, reruns
   -> validated results in results/, quoted in this report
```

The division of responsibility was as follows. The topic, the four research questions, the four hypotheses with their thresholds, the list of methods to compare, the four experiment designs and the leak-free constraint come from the author's plan, written a month before implementation. The agent supplied the choices the plan left open (masking mechanisms, the normalized error metric, validation masks for tuning, out-of-sample imputation rules, the corrected t-test, the comparison baselines), implemented and ran everything, and drafted this report from the plan and the results. Those choices are identified as the agent's in `prompts/problem-formulation.md`. Representative records of problem characterization, method selection and five diagnose-correct-rerun iterations are in `prompts/`. Section 4.8 lists the agent's errors.

---

## 4. Experiment setups and result discussion

### 4.1 Data and exploratory analysis

The data file was obtained from the GitHub mirror cited in Section 9 and matches the published description: 768 rows, 268 with diabetes (34.9%) and 500 without.

**Table 1. Features and missing values.** Statistics are over observed (non-zero) values.

| Feature | Unit | Missing | % missing | Mean | SD | Skewness |
|---|---|---:|---:|---:|---:|---:|
| Pregnancies | count | 0 | 0.0 | 3.85 | 3.37 | 0.90 |
| Glucose | mg/dL | 5 | 0.7 | 121.7 | 30.5 | 0.53 |
| BloodPressure | mm Hg | 35 | 4.6 | 72.4 | 12.4 | 0.13 |
| SkinThickness | mm | 227 | 29.6 | 29.2 | 10.5 | 0.69 |
| Insulin | µU/mL | 374 | 48.7 | 155.5 | 118.8 | 2.16 |
| BMI | kg/m² | 11 | 1.4 | 32.5 | 6.9 | 0.59 |
| DPF | unitless | 0 | 0.0 | 0.47 | 0.33 | 1.92 |
| Age | years | 0 | 0.0 | 33.2 | 11.8 | 1.13 |

![Missing values by feature and diabetes rate by missingness](../results/figures/eda_missingness.png)

**Figure 1.** Left: share of rows with an impossible zero. Right: diabetes rate among rows where each value is missing and where it is observed.

**Missingness is structured.** There are only 11 distinct patterns. Three account for 94% of rows: complete (392 rows, 51.0%), skin thickness and insulin both missing (192 rows, 25.0%), and insulin alone missing (140 rows, 18.2%). Skin thickness is never missing unless insulin is missing too.

**Missingness is not completely at random.** Rows with insulin missing differ from rows with insulin recorded in variables that are fully observed (Welch t-tests): they are older (35.8 against 30.8 years, $p < 10^{-8}$), have had more pregnancies (4.4 against 3.3, $p < 10^{-5}$), have higher blood pressure (74.4 against 70.7, $p < 10^{-4}$) and a lower pedigree function (0.42 against 0.53, $p < 10^{-5}$). MCAR is rejected. Glucose, the strongest predictor of insulin, does not differ (120.7 against 122.6, $p = 0.39$). These facts are compatible with MAR, but MNAR cannot be excluded from the data: if insulin went unmeasured for reasons related to what its value would have been, no analysis of the observed values can reveal it.

**Missingness is not informative about the outcome.** The right panel of Figure 1 compares diabetes rates. For insulin they are 36.9% when missing and 33.0% when observed ($\chi^2$ test, $p = 0.29$); for skin thickness 38.8% and 33.3% ($p = 0.17$). None of the five differences is significant. This bears directly on H3: an indicator of missingness has little to say about the outcome.

![Correlation matrix and singular-value spectrum](../results/figures/eda_correlation_spectrum.png)

**Figure 2.** Left: correlations among the eight features in the 392 complete rows. Right: share of variance carried by each singular component of the standardized complete rows.

**Only three relationships are strong, and the data is not low rank.** The correlations above 0.5 are age with pregnancies (0.68), BMI with skin thickness (0.66) and glucose with insulin (0.58). All others are 0.34 or below. The singular-value spectrum reflects this: the first component carries 32% of the variance, the first two 51%, and five components are needed to pass 87%. The smallest singular value is 34% of the largest. A matrix like this is poorly approximated at low rank, which is a warning for H1 before any imputation is run.

![Insulin distribution and EM convergence](../results/figures/eda_gaussian_em_diagnostics.png)

**Figure 3.** Observed insulin on the raw and log scales with fitted normal curves, and the observed-data log-likelihood of the EM fit to all 768 rows.

**The Gaussian assumption is imperfect.** Insulin has skewness 2.16 on the raw scale and −0.11 after a log transform; the pedigree function and age are also right-skewed. The EM fit to the full data converged in 14 iterations with a monotonically increasing log-likelihood. Its estimate of mean insulin, 151.8, is lower than the mean of the observed values, 155.5: the model infers that the women whose insulin was not recorded would have had slightly lower values than those whose insulin was recorded, given their other measurements.

### 4.2 Experiment E1: reconstruction of hidden values

#### Setup

The truth is known only for recorded values, so E1 uses the 392 complete rows. Entries are hidden, each imputer is fit to the masked matrix, and its values are compared with the hidden truth. Two masking mechanisms are used:

- **Empirical masks.** Each complete row receives the missingness pattern of a row drawn at random from all 768 rows. Hidden entries therefore follow the real pattern: about half of insulin and 30% of skin thickness, usually together. On average 335 entries are hidden per mask.
- **MCAR masks.** Each entry of the five zero-prone columns is hidden independently with probability 0.20, on average 391 entries per mask.

Hyper-parameters were selected on 10 validation masks of the empirical type and then frozen. Reported results use 20 different masks of each type. The baselines were tuned on the same validation masks as the proposed methods.

#### Method selection on validation masks

**Table 2. Validation normalized RMSE on empirical masks** (mean imputation: 0.997).

| Hard-rank SVD | r = 1 | r = 2 | r = 3 | r = 4 | r = 5 | r = 6 | r = 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw scale | 0.985 | 1.384 | 1.418 | 1.435 | 1.257 | 1.468 | 1.014 |
| standardized | 0.946 | **0.936** | 1.097 | 1.033 | 1.237 | 1.748 | 1.526 |

| Soft-Impute, λ / σ₁ | 0.05 | 0.10 | 0.20 | 0.30 | 0.40 | 0.50 | 0.60 | 0.70 | 0.80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| standardized | 0.852 | 0.852 | 0.852 | **0.852** | 0.865 | 0.899 | 0.932 | 0.954 | 0.973 |

| Other candidates | kNN k=5 | k=10 | k=15 | k=25 | EM | EM, log insulin | EM, log insulin, DPF, age | Median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| | 0.892 | 0.854 | 0.848 | **0.845** | **0.820** | 0.841 | 0.834 | 1.022 |

![SVD rank sweep](../results/figures/e1_rank_sweep.png)

**Figure 4.** Hard-rank SVD on validation masks, by rank and scaling.

![Soft-Impute shrinkage sweep](../results/figures/e1_soft_sweep.png)

**Figure 5.** Soft-Impute on validation masks, by shrinkage level.

Three things happened here, each of which changed the analysis.

**The plan's SVD imputer did not work as specified.** On the raw scale the best rank was 1 and every higher rank was worse than mean imputation. Standardizing helped, but the best standardized hard-rank imputer (rank 2) improved on the mean by only 6% on validation masks, and every rank from 3 upward was worse than the mean. The cause is overfitting. A row with insulin and skin thickness missing has six observed numbers. Fitting three or more free coefficients to six numbers and extrapolating gives a noisy estimate, and hard truncation applies no shrinkage to it.

**Soft thresholding fixed this, and its tuning curve is flat.** Soft-Impute reached 0.852. The score is identical for every λ from 0.05 to 0.30 of σ₁. This looked like a bug in which the parameter was being ignored. It is the proposition of Section 3.3: the smallest singular value of the standardized matrix is about a third of the largest, so for λ up to 0.3σ₁ no singular value is zeroed and the fixed point does not depend on λ. Direct comparison confirmed it. The completed matrices for the four values agree to within $3 \times 10^{-8}$ standard deviations, the effective rank is 8, and $U V^\top$ vanishes on the missing entries to $10^{-12}$. At λ = 0.4σ₁ the effective rank drops to 5 and the error rises. On Pima, reducing rank makes the SVD imputer worse. The useful ingredient is shrinkage.

**A transformation that improves the model worsened the score.** Log-transforming insulin makes it nearly symmetric (Figure 3), so EM on the log scale satisfies its assumption better. It scored worse: 0.841 against 0.820. The explanation is that the experiment scores squared error in original units. The best predictor for squared error is the conditional mean, but the exponential of a conditional mean on the log scale is the conditional median on the original scale, which for a right-skewed variable is smaller than the mean. The transformed model is estimating a different quantity from the one being scored. Plain EM was kept.

#### Results on evaluation masks

**Table 3. E1 reconstruction error over 20 evaluation masks.** Reduction is relative to mean imputation, with a 95% confidence interval from the 20 paired masks. "Wins" counts masks on which the method beat the mean.

| Method | Empirical: NRMSE (SD) | Reduction % [95% CI] | Wins | MCAR: NRMSE (SD) | Reduction % [95% CI] | Wins |
|---|---:|---:|---:|---:|---:|---:|
| Mean | 0.978 (0.060) | reference | | 1.000 (0.037) | reference | |
| Median | 0.993 (0.068) | −1.5 [−2.2, −0.8] | 3 | 1.005 (0.040) | −0.5 [−0.9, −0.2] | 4 |
| kNN, k = 25 | 0.832 (0.064) | 15.0 [14.2, 15.7] | 20 | 0.890 (0.038) | 11.0 [10.4, 11.5] | 20 |
| SVD hard, raw scale, r = 1 | 1.003 (0.027) | −2.9 [−5.7, −0.0] | 7 | 1.608 (0.070) | −61.1 [−65.9, −56.3] | 0 |
| SVD hard, standardized, r = 2 | 0.942 (0.057) | 3.6 [1.3, 5.8] | 16 | 0.969 (0.053) | 3.1 [1.2, 4.9] | 17 |
| SVD Soft-Impute | 0.840 (0.064) | 14.2 [13.5, 14.9] | 20 | 0.868 (0.037) | 13.2 [12.7, 13.7] | 20 |
| **EM (Gaussian MLE)** | **0.817** (0.046) | **16.4** [15.6, 17.3] | 20 | **0.844** (0.035) | **15.6** [14.8, 16.5] | 20 |

![E1 reconstruction error](../results/figures/e1_nrmse.png)

**Figure 6.** Reconstruction error by method and masking mechanism.

EM is the best method under both mechanisms and beats mean imputation on all 20 masks of each type. kNN and Soft-Impute are close behind on empirical masks. The plan's SVD imputer in its literal form, on the raw scale, is worse than the mean, and under MCAR masks it is 61% worse: with glucose, blood pressure and BMI now hidden as often as insulin, a rank-1 fit dominated by the insulin column gives poor values for the others.

All iterative fits converged: EM in 12 iterations on average (at most 16), Soft-Impute in 26 (at most 29), standardized hard-rank SVD in 74 (at most 216).

**Table 4. Per-feature RMSE in original units, empirical masks.**

| Method | Glucose | BloodPressure | SkinThickness | Insulin | BMI |
|---|---:|---:|---:|---:|---:|
| Mean | 25.8 | 11.6 | 10.37 | 116.0 | 5.59 |
| kNN, k = 25 | 23.2 | 11.4 | 8.33 | 100.0 | 5.76 |
| SVD hard, standardized, r = 2 | 27.5 | 12.4 | 9.32 | 113.0 | 9.33 |
| SVD Soft-Impute | 23.7 | 11.1 | 8.45 | 101.3 | 5.37 |
| EM | 23.7 | 11.1 | 8.00 | 99.4 | 5.43 |

![Per-feature error](../results/figures/e1_per_feature.png)

**Figure 7.** Per-feature RMSE relative to mean imputation, empirical masks. Glucose, blood pressure and BMI are rarely hidden under this mechanism, so their bars rest on few entries.

The gains are concentrated where the correlations are. EM reduces skin-thickness error from 10.4 to 8.0 mm (23%) and insulin error from 116 to 99 µU/mL (14%).

#### An independent check on the size of the gain

These numbers can be checked against theory. If a feature is predicted linearly from one other feature with correlation $r$, the residual standard deviation is $\sqrt{1 - r^2}$ times the original, so the best possible RMSE reduction from that single predictor is $1 - \sqrt{1 - r^2}$. For skin thickness predicted from BMI ($r = 0.66$) this is 25%; EM achieved 23%. For insulin predicted from glucose ($r = 0.58$) it is 19%; EM achieved 14%. The observed gains are slightly below the single-predictor ideal, which is what one expects when the covariance must itself be estimated from incomplete data and when insulin's relationship with glucose is not exactly linear. The reconstruction results are therefore of the size the correlation structure allows. No imputer can do much better on this dataset because the features do not carry more information about one another than this.

#### Verdict on H1

H1 predicted more than a 15% reduction for both SVD and EM. **It holds for EM and fails for SVD.** EM reduces error by 16.4% on empirical masks, with a confidence interval (15.6 to 17.3) entirely above 15%; under MCAR masks its 15.6% is above the threshold but its interval (14.8 to 16.5) is not. SVD as specified in the plan fails clearly at 3.6%. The improved SVD imputer reaches 14.2% (13.5 to 14.9), which is a large gain but below the threshold, and it achieves it without being low rank.

### 4.3 Experiment E2: does the imputer affect classification?

#### Setup

All 768 rows are used. Repeated stratified 10-fold cross-validation gives 100 train/test pairs. In each, the imputer is fit on the training rows and applied to both parts; features are standardized using training statistics; logistic regression and the RBF SVM are trained and scored on the held-out rows. The imputer settings are those frozen in E1 (kNN with k = 25, Soft-Impute, plain EM). Two rows reproduce protocols from the literature: zeros kept as values (Olaniyi and Khashman, 2014) and means computed from all rows before splitting (Rajendra and Latifi, 2021).

#### Results

**Table 5. E2 test performance, mean over 100 folds.**

| Imputer | LR: AUC | LR: accuracy | SVM: AUC | SVM: accuracy |
|---|---:|---:|---:|---:|
| Mean | 0.8374 | 0.7695 | 0.8296 | 0.7533 |
| Median | 0.8375 | 0.7694 | 0.8300 | 0.7573 |
| kNN | 0.8383 | 0.7697 | 0.8321 | 0.7535 |
| SVD (Soft-Impute) | 0.8378 | 0.7704 | 0.8303 | 0.7530 |
| EM | 0.8383 | 0.7686 | 0.8300 | 0.7542 |
| **Spread across the five** | **0.0009** | 0.0018 | **0.0025** | 0.0043 |
| *Zeros kept (no imputation)* | 0.8317 | 0.7746 | 0.8283 | 0.7642 |
| *Mean from all rows (leaky)* | 0.8373 | 0.7694 | 0.8296 | 0.7539 |

For scale: the standard deviation of AUC across the 100 folds is about 0.040, and the standard deviation of the ten per-repeat means is about 0.004.

![E2 AUC by imputer](../results/figures/e2_auc.png)

**Figure 8.** Test AUC by imputation method. The shaded band is the 0.02 window of H2 centred on mean imputation.

The spread in mean AUC across the five imputers is 0.0009 for logistic regression and 0.0025 for the SVM. Within any single repeat of the cross-validation the spread never exceeded 0.0027 and 0.0048. The largest paired difference from mean imputation is kNN with the SVM, +0.0025 AUC, with a corrected 95% interval of −0.003 to +0.008. EM, the best reconstructor, changes logistic-regression AUC by +0.0009 (corrected interval −0.0008 to +0.0027). The differences between imputers are an order of magnitude smaller than the variation from one shuffle of the folds to the next.

**Verdict on H2: supported**, by a factor of 8 for the SVM and 20 for logistic regression relative to the 0.02 threshold.

#### Why a 16% better reconstruction buys nothing

The reasoning in the plan can be made precise. Under EM an imputed entry is $\hat{x}_M = \mu_M + \Sigma_{MO} \Sigma_{OO}^{-1} (x_O - \mu_O)$, a fixed linear function of the same row's observed features. A linear classifier that already has $x_O$ gains no new information from a linear function of $x_O$; the imputed column only changes how the weight on $x_O$ is distributed. Mean imputation supplies a constant instead, which is also uninformative. The two pipelines can differ only through the effect of the filled values on the fitted weights for rows where the feature is observed, and that effect is small. The real information in a missing insulin value, the part not predictable from the other features, is not recovered by any imputer, because by the check in Section 4.2 the other features do not determine it.

#### Two findings about the comparison protocols

**Leakage from mean imputation is negligible here.** Computing the means from all 768 rows instead of the training rows changes AUC by −0.0001 (corrected interval −0.0004 to +0.0002). A column mean over 768 rows and over 691 of them are nearly the same number. The protocol used by the example paper is wrong in principle, but for mean imputation on this dataset it does not bias the result. That would not hold for an imputer that uses the outcome or has many parameters.

**Keeping the zeros is not obviously worse.** With zeros left in place, logistic-regression AUC is lower by 0.0057 (ordinary interval −0.0096 to −0.0019; corrected interval −0.019 to +0.008), but accuracy is higher by 0.005 for logistic regression and 0.011 for the SVM, again with corrected intervals that include zero. A zero is far outside the range of real values, so after standardization it acts as a crude built-in missingness flag. None of these differences survives the correction for dependence between folds.

### 4.4 Experiment E3: missing-value indicators

#### Setup

Five binary features are appended, one for each zero-prone column, equal to 1 where the value was missing. The plan specifies mean imputation; the same comparison is run with EM to check that the answer does not depend on the imputer. Folds are the same as in E2 and differences are paired by fold.

#### Results

**Table 6. E3: change from adding indicators (with minus without), mean over 100 folds.**

| Classifier | Imputer | Metric | Change | Ordinary 95% CI | Corrected 95% CI |
|---|---|---|---:|---:|---:|
| LR | Mean | AUC | −0.0018 | [−0.0045, +0.0009] | [−0.011, +0.008] |
| LR | Mean | accuracy | +0.0038 | [−0.0002, +0.0078] | [−0.010, +0.018] |
| SVM | Mean | AUC | −0.0022 | [−0.0055, +0.0010] | [−0.014, +0.009] |
| SVM | Mean | accuracy | −0.0033 | [−0.0084, +0.0019] | [−0.021, +0.015] |
| LR | EM | AUC | −0.0021 | [−0.0047, +0.0005] | [−0.011, +0.007] |
| LR | EM | accuracy | +0.0052 | [+0.0013, +0.0091] | [−0.008, +0.019] |
| SVM | EM | AUC | −0.0033 | [−0.0066, +0.0000] | [−0.015, +0.008] |
| SVM | EM | accuracy | −0.0060 | [−0.0109, −0.0011] | [−0.023, +0.011] |

![E3 indicator effect](../results/figures/e3_indicator_effect.png)

**Figure 9.** Effect of indicator features. Thick bars are ordinary and thin bars corrected 95% confidence intervals.

With mean imputation, as specified in the plan, all four ordinary intervals and all four corrected intervals contain zero. AUC falls slightly in every one of the four classifier-imputer combinations. Accuracy moves in opposite directions for the two classifiers: up for logistic regression, down for the SVM. Two of the EM rows have ordinary intervals that exclude zero, with opposite signs, and neither survives the correction.

**Verdict on H3: supported.** Indicators have no consistent effect. This agrees with Section 4.1: missingness is not significantly associated with the outcome for any of the five columns, so a flag for it carries little signal, while five additional features add variance. The plan's expectation of overfitting is consistent with the small but uniform decline in AUC.

### 4.5 Experiment E4: replication of the example paper's feature-selection gain

#### Setup

Rajendra and Latifi (2021) add five binary features to Pima:

- NF1: age ≤ 30 and glucose ≤ 140
- NF2: BMI ≤ 30
- NF3: age ≤ 30 and pregnancies ≤ 3
- NF4: glucose ≤ 140 and blood pressure ≤ 80
- NF5: glucose ≤ 140 and BMI ≤ 45

They then keep eight of the thirteen features "in such a way that they have less correlation among each other and more correlation with the output", and report that logistic-regression accuracy on a 70:30 split rises from 0.7403 to 0.7532. With 231 test patients that is 171 correct against 174.

The paper does not list the eight retained features. Its rule was therefore implemented in two reproducible ways: the eight features with the largest absolute correlation with the outcome, and a greedy version that also skips a feature whose absolute correlation with an already chosen one exceeds 0.8. On the full data both select the same set: glucose, BMI, age and NF1 to NF5. They also agreed on every one of the 100 training sets, so they are reported as one arm. The 13-feature model without selection is included to separate the effect of creating features from the effect of selecting them.

The comparison is run over 100 random 70:30 splits under two protocols. The **paper protocol** replaces zeros by means computed from all rows and selects features using all rows. The **leak-free protocol** computes means and selects features from the training rows of each split.

#### Results

**Table 7. E4: logistic-regression accuracy over 100 random 70:30 splits.**

| Protocol | Model | Accuracy (SD) | Gain over 8 original features | Ordinary 95% CI | Corrected 95% CI | Splits with gain / tie / loss |
|---|---|---:|---:|---:|---:|---:|
| Paper | 8 original features | 0.7684 (0.024) | reference | | | |
| Paper | all 13 features | 0.7705 (0.024) | +0.0020 | [−0.0006, +0.0046] | [−0.015, +0.019] | 51 / 15 / 34 |
| Paper | 8 selected of 13 | 0.7736 (0.023) | +0.0052 | [+0.0017, +0.0086] | [−0.018, +0.028] | 59 / 9 / 32 |
| Leak-free | 8 original features | 0.7685 (0.023) | reference | | | |
| Leak-free | all 13 features | 0.7703 (0.024) | +0.0018 | [−0.0009, +0.0045] | [−0.016, +0.020] | 51 / 15 / 34 |
| Leak-free | 8 selected of 13 | 0.7710 (0.022) | +0.0025 | [−0.0006, +0.0056] | [−0.018, +0.023] | 53 / 11 / 36 |

![E4 paired differences](../results/figures/e4_paired_difference.png)

**Figure 10.** Distribution of the paired accuracy difference over 100 splits. Each bin is one test patient.

Four observations follow.

**The reported gain is a typical outcome of a noisy comparison.** Under the paper's own protocol the average gain is +0.0052, or 1.2 patients of 231, which is 40% of the reported +0.0129. A gain at least as large as the reported one occurred in 37 of 100 splits, and a loss occurred in 32. Whether a single split shows improvement is close to a coin toss weighted 59 to 32.

**Split-to-split variation is larger than the effect.** The baseline accuracy has a standard deviation of 0.024 across splits and ranges from 0.675 to 0.827. The reported improvement of 0.013 is about half of one standard deviation of the quantity being improved. The paper's baseline of 0.7403 is itself on the low side: 88 of our 100 splits gave a higher baseline.

**Part of the gain comes from selecting features on the test data.** Under the leak-free protocol the gain halves to +0.0025. Choosing which features to keep by their correlation with the outcome over all rows uses the test labels. The effect is small in absolute terms, but it is half of the effect being claimed.

**The verdict on significance depends on the test.** Under the paper's protocol the ordinary 95% interval, +0.0017 to +0.0086, excludes zero. That interval treats the 100 splits as independent, which they are not: they are resamples of the same 768 patients. With the correction of Section 3.6 the interval is −0.018 to +0.028. Under the leak-free protocol both intervals include zero.

#### Verdict on H4

H4 predicted that the 95% confidence interval of the paired difference would include zero. **Under the leak-free protocol it does, by either interval. Under the paper's own protocol the answer depends on the interval:** the ordinary interval excludes zero and the corrected one includes it. We regard the corrected interval as the appropriate one, for the reason given, and on that basis H4 is supported. We do not conclude that feature selection has no effect: the point estimate is positive under every protocol. The supported conclusions are that the effect is about half a percentage point or less, that it cannot be distinguished from zero on a dataset of this size once the dependence between splits is respected, and that a single 70:30 split cannot establish it.

This also qualifies the plan. The plan's analysis, an ordinary paired interval over 100 splits, would have rejected H4 under the paper's protocol. The hypothesis was written without specifying how the interval would be computed, and that choice turned out to decide the result.

### 4.6 Summary of validation and iteration

| What was validated | How |
|---|---|
| Correctness of the SVD and EM imputers | seven checks against known answers (Section 3.7) |
| Convergence | convergence flag and iteration count recorded for every fit |
| No tuning on reported numbers | hyper-parameters chosen on 10 validation masks, results on 20 others |
| No leakage in classification | imputer, scaler and feature selection fit on training folds only |
| Size of the reconstruction gain | compared with the bound implied by the correlations (Section 4.2) |
| Statistical claims | ordinary and corrected intervals both reported |
| Reproducibility | fixed seeds; `python run_all.py`; logs in `results/logs/` |

Five diagnose-correct-rerun cycles are recorded in `prompts/iteration-log.md`. The two that changed the conclusions are the replacement of hard-rank SVD by Soft-Impute, which raised the SVD gain from 3.6% to 14.2%, and the investigation of the flat tuning curve, which showed that the gain did not come from low rank.

### 4.7 Final results and interpretation

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1: SVD and EM reduce RMSE by more than 15% | **Supported for EM, rejected for SVD** | EM 16.4% [15.6, 17.3]; Soft-Impute 14.2% [13.5, 14.9]; plan's rank-r SVD 3.6% |
| H2: AUC differs by less than 0.02 across imputers | **Supported** | spread 0.0009 (LR), 0.0025 (SVM) |
| H3: indicators do not significantly change AUC or accuracy | **Supported** | all intervals for mean imputation contain 0 |
| H4: CI of the feature-selection gain includes 0 | **Supported with the corrected interval; depends on the interval under the paper's protocol** | +0.0052 [−0.018, +0.028] corrected; [+0.0017, +0.0086] ordinary |

The recommended imputer for reconstructing Pima values is the Gaussian EM imputer: it had the lowest error under both masking mechanisms, has no tuning parameter, converges in about a dozen iterations, and supplies a full covariance estimate. For predicting diabetes with logistic regression or an SVM the recommendation is different: use mean imputation fit on the training data. It is simpler and performs the same.

Taken together the results describe a dataset in which reconstruction and prediction come apart. The features are only moderately correlated, so an imputer can recover at most about a sixth of the lost precision, and the part it recovers is the part the classifier already had.

### 4.8 Limitations, AI errors and human corrections

#### Limitations of the study

- **E1 measures reconstruction on complete rows.** The 392 complete rows are younger and have had fewer pregnancies than the incomplete rows (Section 4.1). If the relationships between features differ in the incomplete rows, or if insulin is missing not at random, the E1 errors do not describe the real missing values. The truth for those values is not available, so this cannot be tested on this dataset.
- **Hyper-parameters were chosen on the same 392 rows** that were used for evaluation, though on different masks. The selected settings (k = 25, any small λ, plain EM) sit on flat parts of their tuning curves, which limits the risk.
- **The Gaussian model is misspecified** for insulin, the pedigree function and age. The attempt to repair this with log transforms failed on the reported metric for a reason that is understood, but a better treatment (imputing on the log scale and correcting the back-transformation) was not carried out.
- **One dataset, two classifiers.** The finding that imputation does not affect prediction is for 768 rows, eight weakly correlated features, logistic regression and an RBF SVM with default settings. Tree ensembles, which can split on a filled value, may behave differently.
- **The example paper's feature selection was not reproduced exactly** because the paper does not list the retained features. E4 tests a faithful implementation of its stated rule, not its exact feature set.
- **Single imputation.** Every method fills each gap with one value. This understates uncertainty in anything computed afterwards. Multiple imputation is the standard remedy and was not used.
- **Literature coverage.** Three related studies were available as abstracts only (Sisodia and Sisodia, 2018; Jain et al., 2024; Joel et al., 2025).

#### Errors and wrong suggestions by the AI agent

| What went wrong | How it was caught | What was done |
|---|---|---|
| The first SVD imputer stopped at an iteration cap without converging and returned values that looked reasonable but were wrong (maximum error 0.36 on a matrix it should recover exactly) | the low-rank recovery check failed | the agent diagnosed slow convergence on a row with only two observed entries; a convergence flag, a warning and an explicit assertion were added |
| The agent implemented the plan's hard-rank SVD without anticipating that it would overfit | rank sweep on validation masks | Soft-Impute added |
| The agent recommended log-transforming insulin before EM, expecting an improvement | validation masks showed a worse score | suggestion withdrawn; cause explained (Section 4.2) |
| A table and a figure label printed "r=aw" instead of the rank | reading the output | string-handling bug fixed |
| The agent could not open the example paper's Figure 5 to read which features were retained, because the tool for rendering PDF pages was not installed | tool error | selection rule implemented from the text; limitation stated |

Two of the checks in `results/logs/00_checks.txt` print a non-convergence warning. Both come from synthetic cases built to be hard for hard-rank SVD (uncorrelated data, and a deliberately over-parameterized rank-7 fit used as a contrast). They are expected and do not involve the Pima results.

#### Where human judgment was required

- **The hypotheses and their thresholds** were set by the author in advance. The agent reported H1 as failed for SVD when Soft-Impute reached 14.2% against a 15% threshold; it did not adjust the threshold or search for a configuration that would cross it.
- **The reading of H4** required a decision that the agent could describe but not make: the hypothesis as written is rejected by one valid-looking interval and supported by another. The report presents both.
- **Which masking mechanism is primary.** The agent proposed treating empirical masks as primary because they resemble the real missingness. This affects H1 for EM, which clears 15% with its full interval only on empirical masks. Both are reported so the reader can judge.
- **Disclosure of the agent.** The course materials name Codex. The decision to use a different agent and to disclose it was the author's.

---

## 5. Comparison

### 5.1 With the example paper

**Table 8. Comparison with Rajendra and Latifi (2021) on Pima.**

| Quantity | Rajendra and Latifi (2021) | This study |
|---|---|---|
| Evaluation | one 70:30 split | 100 random 70:30 splits; 10 × 10-fold cross-validation |
| Zero handling | column mean, all rows, before splitting | seven imputers, fit on training rows |
| LR accuracy, 8 original features | 0.7403 | 0.768 (SD 0.024, range 0.675 to 0.827) on 70:30 splits; 0.770 in cross-validation |
| LR accuracy after feature selection | 0.7532 | 0.774 (paper protocol); 0.771 (leak-free) |
| Gain from feature selection | +0.0129 | +0.0052 (paper protocol); +0.0025 (leak-free) |
| SVM accuracy | 0.7489 | 0.753 (cross-validation, mean imputation) |
| Uncertainty reported | none | SD across splits; ordinary and corrected 95% intervals |

**Similarities.** The paper's accuracies are inside the range we observe. Its logistic-regression baseline of 0.7403 falls within our span of 0.675 to 0.827 and its SVM figure of 0.7489 is close to our 0.753. The direction of its feature-selection effect matches ours: the average gain is positive under every protocol we tried. Its mean-imputation step, although it leaks, produces essentially the same classifier performance as a leak-free version (a difference of 0.0001 in AUC).

**Differences.** The paper's baseline is lower than ours in 88 of 100 splits. We standardize features before logistic regression and the paper does not say whether it does, which may account for part of this; the rest is consistent with an unlucky split. The size of its gain is 2.5 times our average under its own protocol and five times our leak-free average. Our interpretation is that the paper observed one draw from the distribution in Figure 10 and that the draw was above average. Its further conclusion that feature selection "plays a significant role" in accuracy is not supported at the size reported; the corrected interval for the effect runs from −0.018 to +0.028.

**Implications.** A difference of one percentage point between two pipelines on a single Pima split is not evidence. With 231 test patients the binomial standard error of an accuracy near 0.77 is 0.028, and the standard deviation across splits that we measured is 0.024. Detecting a true difference of 0.005 reliably would need many times more data than Pima has.

### 5.2 With other studies of the Pima dataset

**Table 9. Reported results on Pima and the corresponding figures from this study.**

| Study | Zero handling | Protocol | Reported | Nearest figure here |
|---|---|---|---|---|
| Olaniyi and Khashman (2014) | zeros kept | one split, 500 / 268 | neural network, 82% | LR 0.775, SVM 0.764 with zeros kept (cross-validation) |
| Sisodia and Sisodia (2018) | not established | 10-fold CV (per abstract) | naive Bayes, 76.30% | LR 0.770, SVM 0.753 |
| Mujumdar and Vaidehi (2019) | imputed, method unnamed | random split, ratio not given | LR 76%, best 77% on Pima | LR 0.770 |
| Joshi and Chawan (2018) | not stated | not stated | SVM about 0.79, LR 0.78 | LR 0.770, SVM 0.753 |
| Rajendra and Latifi (2021) | mean, all rows | one 70:30 split | LR 0.740; max voting 0.778 | LR 0.768 |

The figures reported for standard classifiers on Pima cluster between 74% and 79%, and ours fall in the same band. Seen against the split-to-split standard deviation of 0.024, most of the differences between these papers are within noise, whatever their cause. The one clear outlier, 82% from a neural network on a single 500 / 268 split with zeros kept, cannot be compared without repeated splits. Our result that keeping the zeros does not reduce accuracy (0.775 for logistic regression against 0.770 with mean imputation) shows that their preprocessing does not by itself make that figure implausible.

### 5.3 With prior work on imputation

**SVD against kNN.** Troyanskaya et al. (2001) found kNN imputation more robust than SVD imputation on gene-expression matrices, with both better than row averages. The same ordering holds here for the SVD imputer of that era: kNN reduces error by 15.0% and hard-rank SVD by 3.6%. The setting is different, since microarrays have thousands of correlated columns and Pima has eight weakly correlated ones, which makes the low-rank assumption even less appropriate here.

**Soft-Impute.** Mazumder et al. (2010) motivate soft thresholding as a regularized alternative to hard truncation. Our results agree: replacing truncation with shrinkage quadrupled the gain. The proposition in Section 3.3 adds a caveat for small, full-rank matrices: the method's tuning parameter may have no effect over a wide range, and the "low-rank" method may return a full-rank answer.

**Imputation studies on Pima.** Maniruzzaman et al. (2018) and Jain et al. (2024) report that the choice of imputation affects classification on Pima. We find that it does not, for the imputers and classifiers tested, when imputers are fit inside the folds. Two differences in design may explain the disagreement. First, a group-median imputer, as we read the description in Maniruzzaman et al., fills a value using the median of the row's own outcome class; if that is applied to test rows it passes the label to the classifier through the filled feature. None of our imputers uses the outcome. Second, those studies use tree-based classifiers, which can isolate a filled value by splitting on it, and we did not. We have not rerun their pipelines, so this explanation is a hypothesis.

**What is new here.** Among the sources we verified, none evaluates Gaussian EM or Soft-Impute on Pima with in-fold fitting, and none reports reconstruction error and classification performance side by side. The combination is what yields the main conclusion: the best reconstructor is measurably better at reconstruction and indistinguishable in prediction.

### 5.4 Comparison among the methods in this study

**Table 10. Summary across experiments.**

| Method | E1 reduction vs mean (empirical / MCAR) | E2 LR AUC | E2 SVM AUC | Tuning | Assumption |
|---|---:|---:|---:|---|---|
| Mean | 0 / 0 | 0.8374 | 0.8296 | none | none |
| Median | −1.5% / −0.5% | 0.8375 | 0.8300 | none | none |
| kNN | 15.0% / 11.0% | 0.8383 | 0.8321 | k | similar rows exist |
| SVD hard, standardized | 3.6% / 3.1% | not run | not run | rank | low rank |
| SVD Soft-Impute | 14.2% / 13.2% | 0.8378 | 0.8303 | λ (flat) | low nuclear norm |
| EM | 16.4% / 15.6% | 0.8383 | 0.8300 | none | multivariate normal, MAR |

EM, kNN and Soft-Impute all exploit the same three correlations and finish within about two percentage points of each other on empirical masks. EM is the most stable across masking mechanisms. kNN loses more ground under MCAR (15.0% to 11.0%), where the features it needs for finding neighbours are themselves more often hidden.

---

## 6. Conclusion

### 6.1 Key findings

1. **Reconstruction.** A multivariate Gaussian model fit by maximum likelihood with the EM algorithm reconstructs hidden Pima values with 16.4% lower normalized RMSE than mean imputation, on every one of 20 masks. kNN (15.0%) and Soft-Impute (14.2%) are close. The gain is of the size the correlations between features allow.
2. **Low rank is the wrong idea for this dataset.** Rank-truncated SVD imputation, the method in the plan, gains 3.6% at best and is worse than the mean at rank 3 and above. Soft-Impute works, and where it works it is full rank and independent of its tuning parameter, for a reason that can be proved in a few lines.
3. **Prediction is unaffected.** Across five imputers, cross-validated AUC varies by 0.0009 for logistic regression and 0.0025 for an SVM. Missing-value indicators do not help. Mean imputation fit on the training data is sufficient for these classifiers.
4. **The example paper's feature-selection gain does not hold up as reported.** Over 100 splits the average is 0.5 percentage points under the paper's protocol and 0.25 without leakage, against a reported 1.3, and a third of splits show a loss.
5. **How a test is computed can decide a hypothesis.** The ordinary and corrected intervals disagree about H4 under the paper's protocol.

### 6.2 Implications

For anyone using Pima as a benchmark: the handling of zeros can be reported in one sentence and need not be agonized over, provided the classifier is of the kind tested here; but differences of a percentage point between methods should not be reported from a single split. For the course material: the experiment gives a concrete case in which a method that is optimal in one sense (Eckart-Young) is the wrong tool because its assumption fails, and one in which improving a model's fit to its assumptions worsens the metric of interest.

For AI-assisted modelling: the agent was fast and its code was mostly right, but the three most important moments in the project were failures that had to be noticed. A check failed, a planned method underperformed, and a tuning curve looked wrong. In each case the output would have been a plausible table of numbers if nothing had been compared against an expectation. The value came from the checks and from the hypotheses having been fixed beforehand.

### 6.3 Future work

- **Multiple imputation.** Draw several completed datasets from the EM model's conditional distributions and combine results, so that the uncertainty of imputed values is carried into the classifier.
- **A better marginal model.** Fit EM on transformed variables and correct the back-transformation for the mean, or use a Gaussian copula, to address the skewness of insulin without the bias found here.
- **Tree-based classifiers.** Test whether random forests or gradient boosting, which can split on filled values and on indicators, respond to the imputer where linear and kernel classifiers do not.
- **Missing-not-at-random sensitivity analysis.** Shift the imputed insulin values by a range of offsets and see whether any conclusion changes.
- **Other datasets.** Repeat the study on the thyroid and heart-disease datasets listed in the course instructions, which have more features and stronger correlations, where a low-rank model has a better chance.
- **Exact replication of the example paper.** Obtain the retained feature list from the authors.

---

## 7. Acknowledgments

I thank Professor Haiyan Wang for the course, the project framework and the example materials. The Pima Indians Diabetes dataset was collected by the National Institute of Diabetes and Digestive and Kidney Diseases.

**Use of AI.** This project followed the course's AI-assisted modelling track. Claude Code (Anthropic; model Claude Fable 5.2) was used as the AI modelling agent on 29 November 2026. It proposed the concrete methods, wrote and ran all code, produced the figures and tables, and drafted this report from my research plan and the executed results. Claude was also used on 25 October 2026 to brainstorm project directions and to locate and check references for the plan. The research questions, hypotheses, thresholds and experiment designs are mine and were fixed in the plan before implementation. A record of the agent's work, including its errors, is in the repository under `prompts/`.

Citation for the tool: Anthropic. (2026). *Claude Code* (model Claude Fable 5.2) [Large language model coding agent]. https://claude.com/claude-code

## 8. Author contributions

Edwin Huang is the sole author. He chose the topic, wrote the research plan (questions, hypotheses and experiment designs), compiled the related-work notes, directed the AI agent, and is responsible for the content of this report. The AI agent's contributions are described in Sections 3.8 and 7.

## 9. Data availability

The dataset is public. The copy used is `data/raw/pima-indians-diabetes.csv` in the project repository, obtained from <https://github.com/npradaschnor/Pima-Indians-Diabetes-Dataset>; the same data is distributed at <https://www.kaggle.com/datasets/jamaltariqcheema/pima-indians-diabetes-dataset>. All code, results, figures, logs and AI-workflow records are at <https://github.com/ehuangasu/MAT422project>. Running `python run_all.py` regenerates every table and figure.

## 10. References

Bouckaert, R. R., & Frank, E. (2004). Evaluating the replicability of significance tests for comparing learning algorithms. In *Advances in Knowledge Discovery and Data Mining (PAKDD 2004)*, Lecture Notes in Computer Science 3056, 3-12. Springer.

Cai, J.-F., Candès, E. J., & Shen, Z. (2010). A singular value thresholding algorithm for matrix completion. *SIAM Journal on Optimization*, 20(4), 1956-1982.

Candès, E. J., & Recht, B. (2009). Exact matrix completion via convex optimization. *Foundations of Computational Mathematics*, 9(6), 717-772.

Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *Journal of the Royal Statistical Society: Series B*, 39(1), 1-22. https://doi.org/10.1111/j.2517-6161.1977.tb01600.x

Eckart, C., & Young, G. (1936). The approximation of one matrix by another of lower rank. *Psychometrika*, 1(3), 211-218.

Jain, Shukla, & Khare (2024). Analysis of various data imputation techniques for diabetes classification on PIMA dataset. In *IEEE SCEECS 2024*. https://doi.org/10.1109/SCEECS61402.2024.10482050 (abstract consulted)

Joel, L. O., Doorsamy, W., & Paul, B. S. (2025). *International Journal of Data Science and Analytics*, 20(7), 6357-6373. https://doi.org/10.1007/s41060-025-00825-9 (abstract consulted)

Joshi, T. N., & Chawan, P. M. (2018). Logistic regression and SVM based diabetes prediction system. *International Journal of Technology Research and Engineering*, 5(11), 4347-4350.

Little, R. J. A., & Rubin, D. B. (2019). *Statistical Analysis with Missing Data* (3rd ed.). Wiley. https://doi.org/10.1002/9781119482260

Maniruzzaman, M., et al. (2018). Accurate diabetes risk stratification using machine learning: role of missing value and outliers. *Journal of Medical Systems*, 42(5), 92. https://doi.org/10.1007/s10916-018-0940-7

Mazumder, R., Hastie, T., & Tibshirani, R. (2010). Spectral regularization algorithms for learning large incomplete matrices. *Journal of Machine Learning Research*, 11, 2287-2322. https://jmlr.org/papers/v11/mazumder10a.html

Mujumdar, A., & Vaidehi, V. (2019). Diabetes prediction using machine learning algorithms. *Procedia Computer Science*, 165, 292-299. https://doi.org/10.1016/j.procs.2020.01.047

Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52(3), 239-281.

Olaniyi, E. O., & Khashman, A. (2014). Onset diabetes diagnosis using artificial neural network. *International Journal of Scientific and Engineering Research*, 5(10), 754-759.

Pedregosa, F., et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.

Rajendra, P., & Latifi, S. (2021). Prediction of diabetes using logistic regression and ensemble techniques. *Computer Methods and Programs in Biomedicine Update*, 1, 100032. https://doi.org/10.1016/j.cmpbup.2021.100032

Ren, J., & Wang, H. (2023). *Mathematical Methods in Data Science*. Elsevier.

Rubin, D. B. (1976). Inference and missing data. *Biometrika*, 63(3), 581-592.

Sisodia, D., & Sisodia, D. S. (2018). Prediction of diabetes using classification algorithms. *Procedia Computer Science*, 132, 1578-1585. https://doi.org/10.1016/j.procs.2018.05.122 (abstract consulted)

Smith, J. W., Everhart, J. E., Dickson, W. C., Knowler, W. C., & Johannes, R. S. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. In *Proceedings of the Annual Symposium on Computer Application in Medical Care*, 261-265.

Troyanskaya, O., et al. (2001). Missing value estimation methods for DNA microarrays. *Bioinformatics*, 17(6), 520-525. https://doi.org/10.1093/bioinformatics/17.6.520
