# How Much Does Zero-Handling Matter? Imputation on the Pima Indians Diabetes Dataset

MAT 422 (Mathematical Methods in Data Science), Arizona State University, Fall 2026. AI-assisted modeling project by Edwin Huang.

**Final report: [report/final-report.pdf](report/final-report.pdf)** (33 pages). The same report as a web page with formulas rendered by GitHub: [report/final-report.md](report/final-report.md)

## Problem

The Pima Indians Diabetes dataset has 652 physiologically impossible zeros (for example a BMI of 0) in five of its eight features; only 392 of 768 rows are complete. Published studies handle them inconsistently. This project compares seven ways of filling them in and asks two separate questions:

1. Which method reconstructs the missing values best?
2. Does that make any difference to predicting diabetes?

Four hypotheses with numerical thresholds were fixed in a research plan before any code was written. See [problem/problem-statement.md](problem/problem-statement.md).

## Methods

| Imputers | Classifiers | Evaluation |
|---|---|---|
| mean, median, k-nearest neighbours, iterative SVD (hard rank truncation and Soft-Impute), Gaussian maximum likelihood via the EM algorithm | logistic regression, RBF support vector machine | masked-entry normalized RMSE; repeated stratified 10-fold cross-validation with every imputer fit inside the fold; 100 random 70:30 splits; ordinary and Nadeau-Bengio corrected paired tests |

The SVD and EM imputers are written from scratch in [src/imputers.py](src/imputers.py) and verified against known mathematical properties in [tests/test_imputers.py](tests/test_imputers.py).

## Main results

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1: SVD and EM cut reconstruction RMSE by more than 15% vs mean imputation | Rejected for SVD; at the threshold for EM, depending on the metric | EM 16.4% (95% CI 15.6 to 17.3) on normalized RMSE, 14.2% (12.8 to 15.6) on RMSE in original units; Soft-Impute 14.2% and 12.7%; the plan's rank-truncated SVD 3.6% |
| H2: test AUC differs by less than 0.02 across imputers | Supported | spread of 0.0009 for logistic regression and 0.0025 for the SVM |
| H3: missing-value indicator features do not significantly change AUC or accuracy | Supported | every confidence interval for mean imputation contains 0 |
| H4: the feature-selection gain in Rajendra & Latifi (2021), 0.7403 to 0.7532, is within noise | Supported | with the eight features that paper kept, mean gain 0.0000 over 100 splits (95% CI −0.0036 to +0.0036); a gain in 47 splits, a loss in 46 |

The best reconstructor (EM) is measurably better at reconstruction and indistinguishable in prediction. The H1 and H4 rows above were corrected after an independent review of the first draft; see [prompts/iteration-log.md](prompts/iteration-log.md), iteration 7. A side finding: on this dataset the best SVD-based imputer is full rank, and Soft-Impute gives the same answer for every shrinkage level below the smallest singular value. The report proves why.

![Reconstruction error by method](results/figures/e1_nrmse.png)

![Test AUC by imputation method](results/figures/e2_auc.png)

## How to run

Requires Python 3.13 (tested on Windows 11).

```bash
pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs the numerical checks, the four experiments and the exploratory analysis in order, takes a few minutes, and rewrites everything under `results/`. Random seeds are fixed, so the tables reproduce. Steps can also be run one at a time, for example `python src/e1_reconstruction.py`; E2 and E3 need E1 to have run first because they read the hyper-parameters it selects.

## Repository contents

```text
README.md                    this file
problem/problem-statement.md problem, data, hypotheses, assumptions, constraints, success criteria
problem/research-plan-2026-10-25.pdf  the research plan the project carries out (written before any code)
data/raw/                    the dataset as downloaded (768 rows, no header)
src/
  data.py                    loading; impossible zeros become NaN
  imputers.py                SVD (hard and soft) and Gaussian EM imputers, scaled kNN wrapper
  cv_utils.py                leak-free repeated cross-validation; corrected resampled t-test
  eda.py                     missingness, correlation, spectrum and Gaussian diagnostics
  e1_reconstruction.py       E1: hide known values, impute, measure RMSE
  e2_classification.py       E2: effect of the imputer on AUC and accuracy
  e3_indicators.py           E3: missing-value indicator features
  e4_feature_selection.py    E4: replication of the example paper's feature-selection gain
tests/test_imputers.py       seven numerical checks of the imputers
run_all.py                   one-command pipeline
results/
  tables/                    CSV tables behind every number in the report
  figures/                   PNG figures used in the report
  metrics/                   JSON summaries and hypothesis verdicts
  logs/                      console output of each pipeline step
prompts/
  problem-formulation.md     what the student specified and how the agent characterized the problem
  model-selection.md         candidate methods, rationale, and what the evidence overruled
  iteration-log.md           seven diagnose-correct-rerun cycles (incl. an independent review), AI errors, verification checklist
report/final-report.md       the final report (source)
report/final-report.pdf      the same report as a PDF
report/build_pdf.py          rebuilds the HTML and PDF from the Markdown source
notes/                       related-work notes compiled for the research plan
software-info.md             software versions, what is hand-written, interface, run instructions
requirements.txt             pinned dependencies
```

## Software and AI agent

Python 3.13 with numpy, scipy, pandas, scikit-learn and matplotlib. Details are in [software-info.md](software-info.md).

The AI modeling agent was **Claude Code (Anthropic, model Claude Fable 5.2)**. The course materials name Codex; a different agent was used and is disclosed here and in the report. The research questions, hypotheses and experiment designs come from the author's research plan. The agent proposed the concrete methods, wrote and ran the code, diagnosed failures and drafted the report. A second, independent agent reviewed the finished project at the author's request. The agent's work, what it got wrong, and what the review corrected are documented in [prompts/](prompts/).

## Data

Public dataset originally from the National Institute of Diabetes and Digestive and Kidney Diseases, obtained from <https://github.com/npradaschnor/Pima-Indians-Diabetes-Dataset>. No private data, credentials or API keys are used anywhere in this project.
