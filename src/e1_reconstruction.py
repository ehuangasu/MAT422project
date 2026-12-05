"""E1: how well does each imputer reconstruct values that were hidden on purpose?

Ground truth is only available where a value was actually measured, so the
experiment uses the 392 rows that have no impossible zeros, hides some of
their entries, imputes, and compares to the hidden truth.

Two masking mechanisms:
  mcar      - each entry of the five zero-prone columns hidden with prob. 0.20
  empirical - each complete row receives the missingness pattern of a row
              drawn at random from the full 768-row dataset, so the hidden
              entries follow the real pattern (Insulin ~49%, SkinThickness ~30%)

Hyper-parameters (SVD rank and scaling, EM log-transform, kNN k) are chosen
on 10 validation masks (seeds 1000-1009) and then frozen. The reported
numbers come from 20 different evaluation masks (seeds 0-19).

Run:  python src/e1_reconstruction.py
"""
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer

from data import FEATURES, FIGURES, METRICS, TABLES, ZERO_IDX, ensure_dirs, load
from imputers import EMImputer, ScaledKNNImputer, SVDImputer

MECHANISMS = ["empirical", "mcar"]
VAL_SEEDS = range(1000, 1010)
EVAL_SEEDS = range(20)
MCAR_RATE = 0.20
INS, DPF, AGE = FEATURES.index("Insulin"), FEATURES.index("DPF"), FEATURES.index("Age")

BASELINES = {
    "mean": lambda: SimpleImputer(strategy="mean"),
    "median": lambda: SimpleImputer(strategy="median"),
}
KNN_GRID = {f"knn_k{k}": (lambda k=k: ScaledKNNImputer(n_neighbors=k)) for k in (5, 10, 15, 25)}
SVD_GRID = {
    f"svd_{'std' if s else 'raw'}_r{r}": (lambda r=r, s=s: SVDImputer(rank=r, standardize=s))
    for s in (False, True) for r in range(1, 8)
}
SOFT_FRACTIONS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
SOFT_GRID = {
    f"svd_soft_l{int(round(100 * f)):02d}": (lambda f=f: SVDImputer(rank=None, shrink=f, standardize=True))
    for f in SOFT_FRACTIONS
}
EM_GRID = {
    "em_raw": lambda: EMImputer(),
    "em_log_insulin": lambda: EMImputer(log_cols=[INS]),
    "em_log_skewed": lambda: EMImputer(log_cols=[INS, DPF, AGE]),
}
ALL = {**BASELINES, **KNN_GRID, **SVD_GRID, **SOFT_GRID, **EM_GRID}


def make_mask(n, mechanism, rng, full_missing):
    if mechanism == "mcar":
        mask = np.zeros((n, len(FEATURES)), dtype=bool)
        mask[:, ZERO_IDX] = rng.random((n, len(ZERO_IDX))) < MCAR_RATE
        return mask
    return full_missing[rng.integers(0, len(full_missing), size=n)].copy()


def run_one(Xc, sd, mask, make):
    Xm = np.where(mask, np.nan, Xc)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        imp = make()
        Xi = imp.fit_transform(Xm)
    err = (Xi - Xc) / sd
    res = {"nrmse": float(np.sqrt(np.mean(err[mask] ** 2))),
           "rmse_raw": float(np.sqrt(np.mean((Xi - Xc)[mask] ** 2))),
           "n_masked": int(mask.sum()),
           "n_iter": getattr(imp, "n_iter_", np.nan),
           "converged": getattr(imp, "converged_", True),
           "warned": len(w) > 0}
    for j, f in enumerate(FEATURES):
        if mask[:, j].any():
            res[f"rmse_{f}"] = float(np.sqrt(np.mean((Xi - Xc)[mask[:, j], j] ** 2)))
    return res


def run_grid(Xc, sd, full_missing, configs, seeds):
    rows = []
    for mech in MECHANISMS:
        for seed in seeds:
            mask = make_mask(len(Xc), mech, np.random.default_rng(seed), full_missing)
            for name, make in configs.items():
                rows.append({"mechanism": mech, "seed": seed, "method": name,
                             **run_one(Xc, sd, mask, make)})
    return pd.DataFrame(rows)


def main():
    ensure_dirs()
    X, y, _ = load()
    full_missing = np.isnan(X)
    Xc = X[~full_missing.any(axis=1)]
    sd = Xc.std(axis=0)
    print(f"complete rows used as ground truth: {len(Xc)}")

    # ---- stage 1: hyper-parameter selection on validation masks ----
    val = run_grid(Xc, sd, full_missing, ALL, VAL_SEEDS)
    sweep = (val.groupby(["mechanism", "method"])
             .agg(nrmse=("nrmse", "mean"), n_iter=("n_iter", "mean"), converged=("converged", "mean"))
             .reset_index())
    sweep.to_csv(TABLES / "e1_validation_sweep.csv", index=False)
    emp = sweep[sweep.mechanism == "empirical"].set_index("method")["nrmse"]

    def best(prefix):
        cand = emp[[m for m in emp.index if m.startswith(prefix)]]
        return cand.idxmin()

    # Soft-Impute gives the same completion for every lambda below the smallest
    # singular value (see the report), so near-ties are broken towards the
    # largest lambda, which converges fastest.
    soft = emp[list(SOFT_GRID)]
    best_soft = soft[soft <= soft.min() + 1e-4].index[-1]
    chosen = {"knn": best("knn_"), "svd_raw": best("svd_raw_"), "svd_hard": best("svd_std_"),
              "svd_soft": best_soft, "em": best("em_")}
    chosen["svd"] = min((chosen["svd_hard"], chosen["svd_soft"]), key=lambda m: emp[m])
    print("validation NRMSE (empirical masks):")
    print(emp.sort_values().round(4).to_string())
    print("chosen:", chosen)

    # ---- stage 2: frozen configurations on fresh evaluation masks ----
    labels = {
        "svd_raw": f"SVD hard, raw scale (r={chosen['svd_raw'].rsplit('_r', 1)[1]})",
        "svd_hard": f"SVD hard, standardized (r={chosen['svd_hard'].rsplit('_r', 1)[1]})",
        "svd_soft": f"SVD Soft-Impute (lambda={int(chosen['svd_soft'].split('_l')[1]) / 100:.2f} s1)",
    }
    final = {
        "Mean": ALL["mean"], "Median": ALL["median"],
        f"kNN (k={chosen['knn'].split('_k')[1]})": ALL[chosen["knn"]],
        labels["svd_raw"]: ALL[chosen["svd_raw"]],
        labels["svd_hard"]: ALL[chosen["svd_hard"]],
        labels["svd_soft"]: ALL[chosen["svd_soft"]],
        "EM (Gaussian MLE)": ALL["em_raw"],
    }
    if chosen["em"] != "em_raw":
        final[f"EM ({chosen['em'][3:].replace('_', ' ')})"] = ALL[chosen["em"]]
    runs = run_grid(Xc, sd, full_missing, final, EVAL_SEEDS)
    runs.to_csv(TABLES / "e1_runs.csv", index=False)

    summary = []
    for mech in MECHANISMS:
        wide = runs[runs.mechanism == mech].pivot(index="seed", columns="method", values="nrmse")
        ref = wide["Mean"]
        for m in final:
            red = 100 * (1 - wide[m] / ref)
            row = {"mechanism": mech, "method": m, "nrmse_mean": wide[m].mean(), "nrmse_sd": wide[m].std(ddof=1),
                   "pct_reduction_vs_mean": red.mean()}
            if m != "Mean":
                half = stats.t.ppf(0.975, len(red) - 1) * red.std(ddof=1) / np.sqrt(len(red))
                row.update({"reduction_ci_lo": red.mean() - half, "reduction_ci_hi": red.mean() + half,
                            "p_paired_t": stats.ttest_rel(wide[m], ref).pvalue,
                            "p_wilcoxon": stats.wilcoxon(wide[m], ref).pvalue,
                            "wins_out_of_20": int((wide[m] < ref).sum())})
            summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(TABLES / "e1_reconstruction_summary.csv", index=False)

    # Same comparison on pooled RMSE in original units (the plan says "RMSE").
    # This metric is dominated by Insulin, whose errors are about 100 units.
    raw_rows = []
    for mech in MECHANISMS:
        wide = runs[runs.mechanism == mech].pivot(index="seed", columns="method", values="rmse_raw")
        ref = wide["Mean"]
        for m in final:
            red = 100 * (1 - wide[m] / ref)
            half = stats.t.ppf(0.975, len(red) - 1) * red.std(ddof=1) / np.sqrt(len(red))
            raw_rows.append({"mechanism": mech, "method": m, "rmse_raw_mean": wide[m].mean(),
                             "pct_reduction_vs_mean": red.mean(),
                             "reduction_ci_lo": red.mean() - half, "reduction_ci_hi": red.mean() + half})
    raw_summary = pd.DataFrame(raw_rows)
    raw_summary.to_csv(TABLES / "e1_raw_rmse_summary.csv", index=False)
    print(raw_summary.round(3).to_string(index=False))
    print(summary.round(4).to_string(index=False))

    feat_cols = [c for c in runs.columns if c.startswith("rmse_") and c != "rmse_raw"]  # per-feature only
    per_feat = runs.groupby(["mechanism", "method"], sort=False)[feat_cols].mean().reset_index()
    per_feat.columns = [c.replace("rmse_", "") for c in per_feat.columns]
    per_feat.to_csv(TABLES / "e1_per_feature_rmse.csv", index=False)
    print(per_feat.round(3).to_string(index=False))

    conv = runs.groupby("method", sort=False).agg(mean_iter=("n_iter", "mean"), max_iter=("n_iter", "max"),
                                                  converged=("converged", "mean")).reset_index()
    conv.to_csv(TABLES / "e1_convergence.csv", index=False)
    print(conv.to_string(index=False))

    emp_sum = summary[summary.mechanism == "empirical"].set_index("method")
    svd_name = labels["svd_soft"] if chosen["svd"] == chosen["svd_soft"] else labels["svd_hard"]
    em_name = [m for m in final if m.startswith("EM")][-1]
    h1 = {
        "chosen": chosen, "svd_method": svd_name, "em_method": em_name,
        "threshold_pct": 15.0,
        "by_mechanism": {
            mech: {m: {"pct_reduction": float(s.loc[m, "pct_reduction_vs_mean"]),
                       "ci": [float(s.loc[m, "reduction_ci_lo"]), float(s.loc[m, "reduction_ci_hi"])],
                       "meets_15pct": bool(s.loc[m, "pct_reduction_vs_mean"] > 15.0)}
                   for m in (svd_name, em_name)}
            for mech, s in ((mech, summary[summary.mechanism == mech].set_index("method")) for mech in MECHANISMS)
        },
        "pooled_raw_rmse_reduction_pct": {
            mech: {m: float(raw_summary[(raw_summary.mechanism == mech) & (raw_summary.method == m)]
                            ["pct_reduction_vs_mean"].iloc[0]) for m in (svd_name, em_name)}
            for mech in MECHANISMS},
        "validation_fits_not_converged": sorted(sweep.loc[sweep.converged < 1, "method"].unique().tolist()),
        "n_complete_rows": int(len(Xc)),
        "mean_masked_entries": {mech: float(runs[runs.mechanism == mech]["n_masked"].mean()) for mech in MECHANISMS},
    }
    (METRICS / "e1.json").write_text(json.dumps(h1, indent=2))

    # ---- figures ----
    colors = {"Mean": "#9aa0a6", "Median": "#c4c7cc"}
    palette = ["#4c78a8", "#f2b701", "#f58518", "#e4572e", "#2a9d8f", "#76b7b2"]
    for m, c in zip([m for m in final if m not in colors], palette):
        colors[m] = c
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, mech in zip(axes, MECHANISMS):
        s = summary[summary.mechanism == mech]
        ax.barh(s["method"], s["nrmse_mean"], xerr=s["nrmse_sd"], color=[colors[m] for m in s["method"]],
                error_kw={"lw": 1, "capsize": 3})
        for yv, (v, r) in enumerate(zip(s["nrmse_mean"], s["pct_reduction_vs_mean"])):
            ax.text(0.02, yv, f"{v:.3f}" + ("" if abs(r) < 1e-9 else f"  ({-r:+.1f}%)"), va="center", fontsize=9)
        ax.set_title(f"{mech} masks")
        ax.set_xlabel("normalized RMSE of hidden entries (lower is better)")
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("E1: reconstruction error over 20 random masks (bars: mean, whiskers: SD; % change vs mean imputation)")
    fig.tight_layout()
    fig.savefig(FIGURES / "e1_nrmse.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, mech in zip(axes, MECHANISMS):
        s = sweep[sweep.mechanism == mech].set_index("method")["nrmse"]
        for tag, lab, c in (("raw", "raw scale", "#f2b701"), ("std", "standardized", "#e4572e")):
            ax.plot(range(1, 8), [s[f"svd_{tag}_r{r}"] for r in range(1, 8)], "o-", color=c, label=f"SVD, {lab}")
        ax.axhline(s["mean"], color="#9aa0a6", ls="--", label="mean imputation")
        ax.axhline(s[chosen["em"]], color="#2a9d8f", ls=":", label="EM (selected)")
        ax.set_title(f"{mech} masks (validation)")
        ax.set_xlabel("SVD rank r")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("normalized RMSE")
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle("E1: SVD rank and scaling sweep on 10 validation masks")
    fig.tight_layout()
    fig.savefig(FIGURES / "e1_rank_sweep.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, mech in zip(axes, MECHANISMS):
        s = sweep[sweep.mechanism == mech].set_index("method")["nrmse"]
        ax.plot(SOFT_FRACTIONS, [s[k] for k in SOFT_GRID], "o-", color="#e4572e", label="SVD Soft-Impute")
        ax.axhline(s[chosen["svd_hard"]], color="#f58518", ls="-.", label="best hard-truncated SVD")
        ax.axhline(s["mean"], color="#9aa0a6", ls="--", label="mean imputation")
        ax.axhline(s[chosen["em"]], color="#2a9d8f", ls=":", label="EM (selected)")
        ax.set_title(f"{mech} masks (validation)")
        ax.set_xlabel("shrinkage lambda as a fraction of the largest singular value")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("normalized RMSE")
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle("E1: Soft-Impute shrinkage sweep on 10 validation masks")
    fig.tight_layout()
    fig.savefig(FIGURES / "e1_soft_sweep.png", dpi=160)
    plt.close(fig)

    pf = per_feat[per_feat.mechanism == "empirical"].set_index("method").drop(columns="mechanism")
    rel = pf.div(pf.loc["Mean"], axis=1).drop(index="Mean").dropna(axis=1)
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.8 / len(rel)
    for i, (m, r) in enumerate(rel.iterrows()):
        ax.bar(np.arange(len(r)) + i * w, r.values, w, label=m, color=colors[m])
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_xticks(np.arange(rel.shape[1]) + w * (len(rel) - 1) / 2)
    ax.set_xticklabels(rel.columns)
    ax.set_ylabel("RMSE relative to mean imputation")
    ax.set_title("E1: per-feature reconstruction error, empirical masks (below 1 = better than mean)")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "e1_per_feature.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
