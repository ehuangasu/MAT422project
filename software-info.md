# Software information

## Why Python

The problem needs three things: linear algebra primitives (SVD, Cholesky) to write the imputers by hand, standard classifiers and cross-validation utilities that are known to be correct, and plotting. Python with numpy, scipy and scikit-learn covers all three in one scripted workflow, and it is the language used in the MAT 422 homework.

## Environment used for the reported results

| Component | Version |
|---|---|
| Operating system | Windows 11 Pro |
| Python | 3.13.1 |
| numpy | 2.4.2 |
| scipy | 1.15.3 |
| pandas | 2.3.3 |
| scikit-learn | 1.7.2 |
| matplotlib | 3.10.1 |

Install with `pip install -r requirements.txt`.

## What is hand-written and what comes from a library

| Piece | Source |
|---|---|
| Iterative SVD imputer (hard truncation and Soft-Impute) | written for this project, `src/imputers.py`, using `numpy.linalg.svd` |
| Gaussian EM imputer | written for this project, `src/imputers.py`, using `scipy.linalg.cho_factor` / `cho_solve` |
| Corrected resampled t-test | written for this project, `src/cv_utils.py` |
| Mean and median imputation | `sklearn.impute.SimpleImputer` |
| kNN imputation | `sklearn.impute.KNNImputer`, wrapped to standardize first |
| Logistic regression, SVM, scaling, cross-validation splits, AUC | scikit-learn |

## Interface between the student, the AI agent and the software

Native scripting plus structured file exchange, with no external API:

```text
research plan (problem/problem-statement.md)
   -> AI agent proposes methods and writes Python scripts (src/, tests/)
   -> agent runs the scripts from the command line
   -> scripts write CSV tables, JSON metrics, PNG figures and text logs (results/)
   -> agent reads those files, diagnoses problems, revises the code and reruns
   -> final validated results are quoted in the report from the files in results/
```

The AI agent was Claude Code (Anthropic), running the model Claude Fable 5.2 inside VS Code on the author's machine. It had direct access to a shell, so it executed the code itself rather than receiving pasted output. Every number in the report can be traced to a file under `results/`.

## How to run

```bash
pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs the numerical checks, then E1, the exploratory analysis, E2, E3 and E4, and saves each step's console output under `results/logs/`. All random seeds are fixed in the scripts, so the tables reproduce exactly on the same library versions. Individual steps can also be run directly, for example `python src/e1_reconstruction.py`. E2 and E3 read the hyper-parameters that E1 writes to `results/metrics/e1.json`, so E1 must run first.
