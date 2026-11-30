"""Shared evaluation helpers: leak-free cross-validation and paired statistics."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

CV_SEED = 422
N_SPLITS = 10
N_REPEATS = 10

CLASSIFIERS = {
    "LR": lambda: LogisticRegression(max_iter=2000),
    "SVM": lambda: SVC(kernel="rbf", C=1.0, gamma="scale"),
}


def corrected_resampled_ttest(diffs, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test for paired differences.

    Scores from repeated CV / repeated random splits share training data, so
    the ordinary paired t-test understates the variance. The correction
    inflates the variance by (1/k + n_test/n_train) instead of 1/k.
    Returns mean, naive 95% CI, corrected 95% CI and both p-values.
    """
    d = np.asarray(diffs, dtype=float)
    k = len(d)
    mean, var = d.mean(), d.var(ddof=1)
    tcrit = stats.t.ppf(0.975, k - 1)
    se_naive = np.sqrt(var / k)
    se_corr = np.sqrt(var * (1.0 / k + n_test / n_train))

    def p(se):
        if se == 0:
            return 1.0 if mean == 0 else 0.0
        return float(2 * stats.t.sf(abs(mean / se), k - 1))

    return {
        "mean_diff": float(mean), "sd_diff": float(np.sqrt(var)), "k": k,
        "ci_naive_lo": float(mean - tcrit * se_naive), "ci_naive_hi": float(mean + tcrit * se_naive),
        "p_naive": p(se_naive),
        "ci_corr_lo": float(mean - tcrit * se_corr), "ci_corr_hi": float(mean + tcrit * se_corr),
        "p_corr": p(se_corr),
    }


def cv_evaluate(X, y, imputers, pre_imputed=None, classifiers=None, seed=CV_SEED):
    """Repeated stratified 10-fold CV with imputers fit on the training fold only.

    imputers    : {name: factory returning an unfitted imputer}
    pre_imputed : {name: fully imputed matrix computed on ALL rows before
                  splitting}. Used only to reproduce leaky protocols from the
                  literature for comparison.
    Returns a long DataFrame with one row per (repeat, fold, imputer, clf).
    """
    classifiers = classifiers or CLASSIFIERS
    pre_imputed = pre_imputed or {}
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=seed)
    rows = []
    for i, (tr, te) in enumerate(rskf.split(X, y)):
        folds, converged = {}, {}
        for name, make in imputers.items():
            imp = make()
            folds[name] = (imp.fit_transform(X[tr]), imp.transform(X[te]))
            inner = getattr(imp, "imputer", imp)
            converged[name] = bool(getattr(inner, "converged_", True))
        for name, Xfull in pre_imputed.items():
            folds[name] = (Xfull[tr], Xfull[te])
        for name, (Xtr, Xte) in folds.items():
            sc = StandardScaler().fit(Xtr)
            Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
            for cname, make_clf in classifiers.items():
                clf = make_clf().fit(Ztr, y[tr])
                rows.append({
                    "repeat": i // N_SPLITS, "fold": i % N_SPLITS, "imputer": name, "clf": cname,
                    "auc": roc_auc_score(y[te], clf.decision_function(Zte)),
                    "acc": accuracy_score(y[te], clf.predict(Zte)),
                    "n_train": len(tr), "n_test": len(te),
                    "imputer_converged": converged.get(name, True),
                })
    return pd.DataFrame(rows)


def summarize(df, metrics=("auc", "acc")):
    """Mean and SD over all 100 folds, plus SD of the 10 per-repeat means."""
    out = []
    for (clf, imp), g in df.groupby(["clf", "imputer"], sort=False):
        row = {"clf": clf, "imputer": imp}
        for m in metrics:
            row[f"{m}_mean"] = g[m].mean()
            row[f"{m}_sd_folds"] = g[m].std(ddof=1)
            row[f"{m}_sd_repeats"] = g.groupby("repeat")[m].mean().std(ddof=1)
        out.append(row)
    return pd.DataFrame(out)


def paired_vs(df, reference, metrics=("auc", "acc")):
    """Corrected paired comparison of every imputer against `reference`."""
    out = []
    for clf, g in df.groupby("clf", sort=False):
        wide = {m: g.pivot_table(index=["repeat", "fold"], columns="imputer", values=m) for m in metrics}
        n_tr, n_te = g["n_train"].mean(), g["n_test"].mean()
        for imp in wide[metrics[0]].columns:
            if imp == reference:
                continue
            for m in metrics:
                res = corrected_resampled_ttest(wide[m][imp] - wide[m][reference], n_tr, n_te)
                out.append({"clf": clf, "imputer": imp, "reference": reference, "metric": m, **res})
    return pd.DataFrame(out)
