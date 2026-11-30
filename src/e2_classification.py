"""E2: does the choice of imputer change downstream diabetes classification?

Repeated stratified 10-fold cross-validation (10 repeats = 100 folds).
Every imputer is fit on the training fold only and then applied to the
held-out fold. Two comparison rows from the literature are added:
  "Zeros kept"            - no imputation (Olaniyi & Khashman 2014)
  "Mean, all rows (leaky)" - column means computed on all 768 rows before
                            splitting (Rajendra & Latifi 2021)

Imputer hyper-parameters are the ones frozen in E1 (results/metrics/e1.json).

Run:  python src/e2_classification.py   (after e1_reconstruction.py)
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.impute import SimpleImputer

from cv_utils import cv_evaluate, paired_vs, summarize
from data import FIGURES, METRICS, TABLES, ensure_dirs, load
from e1_reconstruction import ALL

H2_SET = ["Mean", "Median", "kNN", "SVD", "EM"]


def frozen_imputers():
    chosen = json.loads((METRICS / "e1.json").read_text())["chosen"]
    svd = chosen["svd"]
    return {
        "Mean": ALL["mean"], "Median": ALL["median"],
        "kNN": ALL[chosen["knn"]], "SVD": ALL[svd], "EM": ALL[chosen["em"]],
    }, {"kNN": chosen["knn"], "SVD": svd, "EM": chosen["em"]}


def main():
    ensure_dirs()
    X, y, _ = load()
    imputers, config = frozen_imputers()
    imputers = {"Zeros kept": lambda: SimpleImputer(strategy="constant", fill_value=0.0), **imputers}
    leaky = {"Mean, all rows (leaky)": SimpleImputer(strategy="mean").fit_transform(X)}
    df = cv_evaluate(X, y, imputers, pre_imputed=leaky)
    df.to_csv(TABLES / "e2_folds.csv", index=False)
    summ = summarize(df)
    summ.to_csv(TABLES / "e2_classification_summary.csv", index=False)
    paired = paired_vs(df, "Mean")
    paired.to_csv(TABLES / "e2_paired_vs_mean.csv", index=False)
    print(summ.round(4).to_string(index=False))
    print(paired[paired.metric == "auc"].round(4).to_string(index=False))

    h2 = {"config": config, "threshold": 0.02, "by_clf": {},
          "all_imputer_fits_converged": bool(df["imputer_converged"].all())}
    for clf, g in summ.groupby("clf", sort=False):
        s = g.set_index("imputer").loc[H2_SET]
        per_rep = (df[(df.clf == clf) & df.imputer.isin(H2_SET)]
                   .groupby(["repeat", "imputer"])["auc"].mean().unstack())
        rep_range = per_rep.max(axis=1) - per_rep.min(axis=1)
        h2["by_clf"][clf] = {
            "auc_by_imputer": {k: float(v) for k, v in s["auc_mean"].items()},
            "auc_range": float(s["auc_mean"].max() - s["auc_mean"].min()),
            "best": s["auc_mean"].idxmax(), "worst": s["auc_mean"].idxmin(),
            "max_range_within_any_repeat": float(rep_range.max()),
            "acc_range": float(s["acc_mean"].max() - s["acc_mean"].min()),
            "h2_supported": bool(s["auc_mean"].max() - s["auc_mean"].min() < 0.02),
        }
    (METRICS / "e2.json").write_text(json.dumps(h2, indent=2))
    print(json.dumps(h2, indent=2))

    order = list(imputers) + list(leaky)
    colors = {"Zeros kept": "#9aa0a6", "Mean": "#6b7280", "Median": "#c4c7cc", "kNN": "#4c78a8",
              "SVD": "#e4572e", "EM": "#2a9d8f", "Mean, all rows (leaky)": "#b279a2"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, clf in zip(axes, ("LR", "SVM")):
        s = summ[summ.clf == clf].set_index("imputer").loc[order]
        ypos = np.arange(len(order))
        ax.errorbar(s["auc_mean"], ypos, xerr=s["auc_sd_repeats"], fmt="none", ecolor="#444", capsize=3, lw=1)
        ax.scatter(s["auc_mean"], ypos, color=[colors[o] for o in order], s=70, zorder=3)
        for yv, v in zip(ypos, s["auc_mean"]):
            ax.text(v, yv - 0.28, f"{v:.4f}", ha="center", fontsize=9)
        ref = s.loc["Mean", "auc_mean"]
        ax.axvspan(ref - 0.01, ref + 0.01, color="#f2b701", alpha=0.15, label="0.02-wide band centred on Mean")
        ax.set_yticks(ypos)
        ax.set_yticklabels(order)
        ax.invert_yaxis()
        ax.set_title({"LR": "Logistic regression", "SVM": "SVM (RBF kernel)"}[clf])
        ax.set_xlabel("test AUC")
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels_ = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels_, frameon=False, fontsize=9, loc="lower center")
    fig.suptitle("E2: test AUC by imputation method, repeated 10-fold CV "
                 "(dot: mean of 100 folds; whiskers: SD of the 10 repeat means)", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIGURES / "e2_auc.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
