"""E3: do missing-value indicator features help prediction?

For every zero-prone column an extra 0/1 feature records whether the value
was originally missing. The plan asks this for mean imputation; the same
comparison is added for the EM imputer as a check that the answer does not
depend on the imputer. Same repeated stratified 10-fold CV as E2, paired
by fold, with the Nadeau-Bengio corrected t-test.

Run:  python src/e3_indicators.py   (after e1_reconstruction.py)
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from cv_utils import corrected_resampled_ttest, cv_evaluate, summarize
from data import FIGURES, METRICS, TABLES, ZERO_COLS, ZERO_IDX, ensure_dirs, load
from e2_classification import frozen_imputers


class WithIndicators(BaseEstimator, TransformerMixin):
    """Wrap an imputer and append one missingness indicator per zero-prone column."""

    def __init__(self, imputer):
        self.imputer = imputer

    def fit(self, X, y=None):
        self.imputer.fit(X)
        return self

    def _stack(self, Xi, X):
        return np.hstack([Xi, np.isnan(X)[:, ZERO_IDX].astype(float)])

    def fit_transform(self, X, y=None):
        return self._stack(self.imputer.fit_transform(X), X)

    def transform(self, X):
        return self._stack(self.imputer.transform(X), X)


def main():
    ensure_dirs()
    X, y, _ = load()
    base, _ = frozen_imputers()
    imputers = {
        "Mean": base["Mean"], "Mean + indicators": lambda: WithIndicators(base["Mean"]()),
        "EM": base["EM"], "EM + indicators": lambda: WithIndicators(base["EM"]()),
    }
    df = cv_evaluate(X, y, imputers)
    df.to_csv(TABLES / "e3_folds.csv", index=False)
    summ = summarize(df)
    summ.to_csv(TABLES / "e3_indicator_summary.csv", index=False)
    print(summ.round(4).to_string(index=False))

    rows = []
    for clf in ("LR", "SVM"):
        g = df[df.clf == clf]
        for b in ("Mean", "EM"):
            for metric in ("auc", "acc"):
                wide = g.pivot_table(index=["repeat", "fold"], columns="imputer", values=metric)
                res = corrected_resampled_ttest(wide[f"{b} + indicators"] - wide[b],
                                                g["n_train"].mean(), g["n_test"].mean())
                rows.append({"clf": clf, "imputer": b, "metric": metric, **res})
    import pandas as pd
    paired = pd.DataFrame(rows)
    paired.to_csv(TABLES / "e3_paired_indicator_effect.csv", index=False)
    print(paired.round(4).to_string(index=False))
    plan = paired[paired.imputer == "Mean"]
    (METRICS / "e3.json").write_text(json.dumps({
        "indicator_columns": ZERO_COLS,
        "mean_imputer": plan.to_dict(orient="records"),
        "h3_supported": bool(((plan.ci_corr_lo <= 0) & (plan.ci_corr_hi >= 0)).all()),
        "all": paired.to_dict(orient="records"),
    }, indent=2))

    fig, ax = plt.subplots(figsize=(9, 4))
    labels, ypos = [], np.arange(len(paired))
    for i, r in paired.reset_index(drop=True).iterrows():
        c = "#4c78a8" if r.metric == "auc" else "#e4572e"
        ax.plot([r.ci_corr_lo, r.ci_corr_hi], [i, i], color=c, lw=2)
        ax.plot([r.ci_naive_lo, r.ci_naive_hi], [i, i], color=c, lw=6, alpha=0.35)
        ax.scatter([r.mean_diff], [i], color=c, zorder=3)
        labels.append(f"{r.clf}, {r.imputer}, {'AUC' if r.metric == 'auc' else 'accuracy'}")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("change from adding 5 missingness indicators (dot: mean of 100 folds;\n"
                  "thick: naive 95% CI; thin: corrected 95% CI)")
    ax.set_title("E3: effect of missing-value indicator features")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "e3_indicator_effect.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
