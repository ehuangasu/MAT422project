"""Exploratory analysis and model diagnostics used in the report.

- how much is missing, in which patterns, and whether missingness is
  related to the outcome (evidence about MCAR vs MAR/MNAR)
- correlation structure and singular-value spectrum (is the data low rank?)
- Gaussian-assumption diagnostics for the EM model
- EM log-likelihood trace on the full dataset

Run:  python src/eda.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from data import FEATURES, FIGURES, METRICS, TABLES, ZERO_COLS, ZERO_IDX, ensure_dirs, load
from imputers import EMImputer, SVDImputer


def main():
    ensure_dirs()
    X, y, _ = load()
    miss = np.isnan(X)
    n = len(y)

    # ---- missingness per column and its association with the outcome ----
    rows = []
    for j in ZERO_IDX:
        m = miss[:, j]
        table = np.array([[np.sum(m & (y == 1)), np.sum(m & (y == 0))],
                          [np.sum(~m & (y == 1)), np.sum(~m & (y == 0))]])
        chi2, p, _, _ = stats.chi2_contingency(table)
        rows.append({"feature": FEATURES[j], "n_missing": int(m.sum()), "pct_missing": 100 * m.mean(),
                     "diabetes_rate_if_missing": y[m].mean(), "diabetes_rate_if_observed": y[~m].mean(),
                     "chi2": chi2, "p_value": p})
    missing = pd.DataFrame(rows)
    missing.to_csv(TABLES / "eda_missingness.csv", index=False)
    print(missing.round(4).to_string(index=False))

    pats = pd.DataFrame(miss[:, ZERO_IDX].astype(int), columns=ZERO_COLS)
    patterns = pats.value_counts().reset_index(name="rows")
    patterns["pct_rows"] = 100 * patterns["rows"] / n
    patterns.to_csv(TABLES / "eda_missing_patterns.csv", index=False)
    print(patterns.to_string(index=False))

    # does missing insulin depend on observed variables? (MCAR would say no)
    ins_missing = miss[:, FEATURES.index("Insulin")]
    dep = []
    for f in ("Pregnancies", "Glucose", "BloodPressure", "BMI", "DPF", "Age"):
        col = X[:, FEATURES.index(f)]
        a, b = col[ins_missing & ~np.isnan(col)], col[~ins_missing & ~np.isnan(col)]
        t = stats.ttest_ind(a, b, equal_var=False)
        dep.append({"feature": f, "mean_if_insulin_missing": a.mean(), "mean_if_insulin_observed": b.mean(),
                    "welch_t": t.statistic, "p_value": t.pvalue})
    dep = pd.DataFrame(dep)
    dep.to_csv(TABLES / "eda_insulin_missing_vs_observed.csv", index=False)
    print(dep.round(4).to_string(index=False))

    # ---- descriptive statistics ----
    desc = pd.DataFrame(X, columns=FEATURES).describe().T
    desc["skewness"] = [stats.skew(X[~miss[:, j], j]) for j in range(X.shape[1])]
    desc.to_csv(TABLES / "eda_descriptive.csv")
    print(desc.round(3).to_string())

    # ---- correlation and spectrum on complete rows ----
    Xc = X[~miss.any(axis=1)]
    Zc = (Xc - Xc.mean(0)) / Xc.std(0)
    corr = np.corrcoef(Zc.T)
    pd.DataFrame(corr, index=FEATURES, columns=FEATURES).to_csv(TABLES / "eda_correlation_complete_rows.csv")
    s = np.linalg.svd(Zc, compute_uv=False)
    energy = np.cumsum(s ** 2) / np.sum(s ** 2)
    pd.DataFrame({"component": range(1, 9), "singular_value": s, "variance_share": s ** 2 / np.sum(s ** 2),
                  "cumulative_share": energy}).to_csv(TABLES / "eda_singular_values.csv", index=False)
    print("cumulative variance share:", energy.round(3))

    # ---- EM on the full data: convergence and fitted parameters ----
    em = EMImputer().fit(X)
    ll = np.array(em.loglik_)
    sd_em = np.sqrt(np.diag(em.cov_))
    corr_em = em.cov_ / np.outer(sd_em, sd_em)
    pd.DataFrame({"feature": FEATURES, "em_mean": em.mean_, "em_sd": sd_em,
                  "observed_mean": np.nanmean(X, 0), "observed_sd": np.nanstd(X, 0)}).to_csv(
        TABLES / "eda_em_parameters.csv", index=False)
    pd.DataFrame(corr_em, index=FEATURES, columns=FEATURES).to_csv(TABLES / "eda_em_correlation.csv")
    # Soft-Impute plateau on Pima: completions for lambda <= 0.3 s1 coincide
    rng = np.random.default_rng(1000)
    vmask = miss[rng.integers(0, n, size=len(Xc))]
    Xm = np.where(vmask, np.nan, Xc)
    fits = {f: SVDImputer(rank=None, shrink=f, standardize=True, clip=False, tol=1e-10, max_iter=20000).fit(Xm)
            for f in (0.05, 0.30, 0.40)}
    comp = {f: (imp.transform(Xm) - Xc.mean(0)) / Xc.std(0) for f, imp in fits.items()}
    Zs = (fits[0.30].transform(Xm) - fits[0.30].center_) / fits[0.30].scale_
    U_, s_, Vt_ = np.linalg.svd(Zs, full_matrices=False)
    plateau = {
        "max_gap_lambda_0.05_vs_0.30_in_sd": float(np.abs(comp[0.05] - comp[0.30]).max()),
        "max_gap_lambda_0.05_vs_0.40_in_sd": float(np.abs(comp[0.05] - comp[0.40]).max()),
        "effective_rank": {str(f): int(imp.effective_rank_) for f, imp in fits.items()},
        "smallest_over_largest_singular_value": float(s_[-1] / s_[0]),
        "max_abs_UVt_on_missing_entries": float(np.abs((U_ @ Vt_)[vmask]).max()),
    }
    ins_col, glu_col = FEATURES.index("Insulin"), FEATURES.index("Glucose")
    Xmean = np.where(miss, np.nanmean(X, axis=0), X)
    both = ~miss[:, ins_col] & ~miss[:, glu_col]
    diag = {
        "skew_insulin": float(stats.skew(X[~ins_missing, ins_col])),
        "skew_log_insulin": float(stats.skew(np.log(X[~ins_missing, ins_col]))),
        "corr_glucose_insulin_observed_pairs": float(np.corrcoef(X[both, glu_col], X[both, ins_col])[0, 1]),
        "corr_glucose_insulin_after_mean_imputation": float(np.corrcoef(Xmean[:, glu_col], Xmean[:, ins_col])[0, 1]),
    }
    print("plateau:", plateau)
    print("diagnostics:", diag)
    soft_cfg = json.loads((METRICS / "e1.json").read_text())["chosen"] if (METRICS / "e1.json").exists() else {}
    (METRICS / "eda.json").write_text(json.dumps({
        "n_rows": n, "n_complete": int(len(Xc)), "em_iterations": int(em.n_iter_), "em_converged": bool(em.converged_),
        "em_loglik_first": float(ll[0]), "em_loglik_last": float(ll[-1]),
        "em_loglik_monotone": bool(np.all(np.diff(ll) >= -1e-8 * np.abs(ll[:-1]))),
        "cumulative_variance_share": energy.tolist(), "e1_chosen": soft_cfg,
        "soft_impute_plateau": plateau, "diagnostics": diag,
    }, indent=2))
    print("EM iterations", em.n_iter_, "monotone", bool(np.all(np.diff(ll) >= -1e-8 * np.abs(ll[:-1]))))

    # ---- figures ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    ax.barh(missing["feature"], missing["pct_missing"], color="#4c78a8")
    for i, (p_, k) in enumerate(zip(missing["pct_missing"], missing["n_missing"])):
        ax.text(p_ + 0.8, i, f"{k} rows ({p_:.1f}%)", va="center", fontsize=9)
    ax.set_xlim(0, 62)
    ax.invert_yaxis()
    ax.set_xlabel("% of 768 rows recorded as an impossible zero")
    ax.set_title("Missing values by feature")
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    w = 0.38
    xpos = np.arange(len(missing))
    ax.bar(xpos - w / 2, missing["diabetes_rate_if_missing"], w, color="#e4572e", label="value missing")
    ax.bar(xpos + w / 2, missing["diabetes_rate_if_observed"], w, color="#9aa0a6", label="value observed")
    ax.axhline(y.mean(), color="k", lw=0.8, ls="--")
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"{f}\n(n={k})" for f, k in zip(missing["feature"], missing["n_missing"])], fontsize=8)
    ax.set_ylabel("share of rows with diabetes")
    ax.set_title("Diabetes rate by missingness (dashed: overall 34.9%)")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_missingness.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(8))
    ax.set_xticklabels(FEATURES, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(8))
    ax.set_yticklabels(FEATURES, fontsize=8)
    for i in range(8):
        for j in range(8):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(corr[i, j]) > 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Correlation matrix, 392 complete rows")
    ax = axes[1]
    ax.bar(range(1, 9), s ** 2 / np.sum(s ** 2), color="#4c78a8", label="share of variance")
    ax.plot(range(1, 9), energy, "o-", color="#e4572e", label="cumulative")
    for k, e in enumerate(energy, start=1):
        ax.text(k, e + 0.02, f"{e:.2f}", ha="center", fontsize=8)
    ax.set_xlabel("singular component of the standardized data")
    ax.set_ylim(0, 1.1)
    ax.set_title("Singular-value spectrum: the data is not close to low rank")
    ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_correlation_spectrum.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    ins = X[~ins_missing, FEATURES.index("Insulin")]
    for ax, vals, title in ((axes[0], ins, "Insulin (observed, raw)"), (axes[1], np.log(ins), "log Insulin")):
        ax.hist(vals, bins=30, color="#4c78a8", edgecolor="white", density=True)
        grid = np.linspace(vals.min(), vals.max(), 200)
        ax.plot(grid, stats.norm.pdf(grid, vals.mean(), vals.std()), color="#e4572e", label="fitted normal")
        ax.set_title(f"{title}, skewness {stats.skew(vals):.2f}")
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    ax = axes[2]
    ax.plot(range(1, len(ll) + 1), ll, "o-", color="#2a9d8f", ms=3)
    ax.set_xlabel("EM iteration")
    ax.set_ylabel("observed-data log-likelihood")
    ax.set_title(f"EM on all 768 rows: converged in {em.n_iter_} iterations")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_gaussian_em_diagnostics.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
