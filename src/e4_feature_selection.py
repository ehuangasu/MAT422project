"""E4: is the feature-selection gain reported by Rajendra & Latifi (2021) real?

The paper reports, for one 70:30 split of Pima, logistic-regression accuracy
0.7403 before and 0.7532 after adding five hand-made binary features
(NF1-NF5) and keeping eight features chosen from a correlation heat map.
That is a difference of 3 of 231 test patients.

Here the same comparison is repeated over 100 random 70:30 splits. The
eight features the paper kept are not listed in its text but are shown on
the axes of its Fig. 5: Glucose, Insulin, BMI, Age, NF1, NF2, NF4, NF5.
That fixed set is the primary arm ("fig5"). The paper's stated rule ("less
correlation among each other and more correlation with the output") is also
implemented in two reproducible ways as a secondary arm, and the unselected
13-feature model is included as well.

Two protocols:
  paper     - zeros replaced by column means of ALL rows before splitting and
              features selected on ALL rows (what the paper describes)
  leak_free - means and feature selection computed on the training rows only

Run:  python src/e4_feature_selection.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from cv_utils import corrected_resampled_ttest
from data import FEATURES, FIGURES, METRICS, TABLES, ensure_dirs, load

N_SPLITS = 100
TEST_SIZE = 0.30
REPORTED_BEFORE, REPORTED_AFTER = 0.7403, 0.7532
REPORTED_GAIN = REPORTED_AFTER - REPORTED_BEFORE
NF = ["NF1", "NF2", "NF3", "NF4", "NF5"]
ALL13 = FEATURES + NF
REDUNDANCY = 0.80
PAPER_FIG5 = ["Glucose", "Insulin", "BMI", "Age", "NF1", "NF2", "NF4", "NF5"]
FIG5_IDX = np.array([ALL13.index(f) for f in PAPER_FIG5])
SELECTED_ARMS = ("all13", "fig5", "fs_top8", "fs_greedy8")
ix = {f: i for i, f in enumerate(FEATURES)}


def add_new_features(X):
    """NF1-NF5 exactly as defined in Section 4.6.1 of the paper."""
    age, glu, bmi = X[:, ix["Age"]], X[:, ix["Glucose"]], X[:, ix["BMI"]]
    preg, bp = X[:, ix["Pregnancies"]], X[:, ix["BloodPressure"]]
    nf = np.column_stack([
        (age <= 30) & (glu <= 140),
        bmi <= 30,
        (age <= 30) & (preg <= 3),
        (glu <= 140) & (bp <= 80),
        (glu <= 140) & (bmi <= 45),
    ]).astype(float)
    return np.hstack([X, nf])


def select_top8(X13, y):
    """Eight features with the largest |correlation| with the outcome."""
    r = np.abs([np.corrcoef(X13[:, j], y)[0, 1] for j in range(X13.shape[1])])
    return np.sort(np.argsort(-r)[:8])


def select_greedy8(X13, y):
    """Most output-correlated first; skip a feature whose |correlation| with an
    already selected feature exceeds REDUNDANCY; top up by relevance if needed."""
    r = np.abs([np.corrcoef(X13[:, j], y)[0, 1] for j in range(X13.shape[1])])
    C = np.abs(np.corrcoef(X13.T))
    order = np.argsort(-r)
    chosen = []
    for j in order:
        if len(chosen) == 8:
            break
        if all(C[j, k] < REDUNDANCY for k in chosen):
            chosen.append(j)
    for j in order:
        if len(chosen) == 8:
            break
        if j not in chosen:
            chosen.append(j)
    return np.sort(chosen)


def lr_accuracy(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr), ytr)
    return clf.score(sc.transform(Xte), yte)


def main():
    ensure_dirs()
    X, y, _ = load()
    idx = np.arange(len(y))
    X_full_mean = SimpleImputer(strategy="mean").fit_transform(X)
    X13_full = add_new_features(X_full_mean)
    sel_full = {"top8": select_top8(X13_full, y), "greedy8": select_greedy8(X13_full, y)}
    print("selected on all rows (paper protocol):")
    for k, v in sel_full.items():
        print(f"  {k}: {[ALL13[j] for j in v]}")

    rows, picks = [], []
    for seed in range(N_SPLITS):
        tr, te = train_test_split(idx, test_size=TEST_SIZE, random_state=seed)
        for protocol in ("paper", "leak_free"):
            if protocol == "paper":
                Xtr13, Xte13 = X13_full[tr], X13_full[te]
                sel = sel_full
            else:
                imp = SimpleImputer(strategy="mean").fit(X[tr])
                Xtr13, Xte13 = add_new_features(imp.transform(X[tr])), add_new_features(imp.transform(X[te]))
                sel = {"top8": select_top8(Xtr13, y[tr]), "greedy8": select_greedy8(Xtr13, y[tr])}
                picks.append({"seed": seed, **{f: int(j in sel["greedy8"]) for j, f in enumerate(ALL13)}})
            arms = {"base8": np.arange(8), "all13": np.arange(13), "fig5": FIG5_IDX,
                    "fs_top8": sel["top8"], "fs_greedy8": sel["greedy8"]}
            for arm, cols in arms.items():
                rows.append({"seed": seed, "protocol": protocol, "arm": arm, "n_test": len(te), "n_train": len(tr),
                             "acc": lr_accuracy(Xtr13[:, cols], y[tr], Xte13[:, cols], y[te])})
    runs = pd.DataFrame(rows)
    runs.to_csv(TABLES / "e4_runs.csv", index=False)
    pd.DataFrame(picks).drop(columns="seed").mean().rename("selection_frequency").to_csv(
        TABLES / "e4_selection_frequency.csv")

    n_te, n_tr = runs["n_test"].iloc[0], runs["n_train"].iloc[0]
    summary, out = [], {"reported_gain": REPORTED_GAIN, "n_test": int(n_te), "n_splits": N_SPLITS,
                        "one_patient": 1.0 / n_te, "selected_all_rows": {k: [ALL13[j] for j in v] for k, v in sel_full.items()}}
    for protocol in ("paper", "leak_free"):
        wide = runs[runs.protocol == protocol].pivot(index="seed", columns="arm", values="acc")
        base = wide["base8"]
        summary.append({"protocol": protocol, "arm": "base8", "acc_mean": base.mean(), "acc_sd": base.std(ddof=1),
                        "acc_min": base.min(), "acc_max": base.max()})
        for arm in SELECTED_ARMS:
            d = wide[arm] - base
            res = corrected_resampled_ttest(d, n_tr, n_te)
            summary.append({"protocol": protocol, "arm": arm, "acc_mean": wide[arm].mean(), "acc_sd": wide[arm].std(ddof=1),
                            "acc_min": wide[arm].min(), "acc_max": wide[arm].max(), **res,
                            "share_gain_ge_reported": float((d >= REPORTED_GAIN - 1e-9).mean()),
                            "share_positive": float((d > 0).mean()), "share_zero": float((d == 0).mean()),
                            "share_negative": float((d < 0).mean())})
        out[protocol] = {"base_acc_mean": float(base.mean()), "base_acc_sd": float(base.std(ddof=1)),
                         "share_base_ge_reported_before": float((base >= REPORTED_BEFORE).mean())}
    summary = pd.DataFrame(summary)
    summary.to_csv(TABLES / "e4_feature_selection_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    out["paper_fig5_features"] = PAPER_FIG5
    # is the gain larger under the paper's (leaky) protocol than without leakage?
    out["paper_minus_leak_free_gain"] = {}
    for arm in ("fig5", "fs_greedy8"):
        w = runs[runs.arm.isin([arm, "base8"])].pivot_table(index="seed", columns=["protocol", "arm"], values="acc")
        dd = (w[("paper", arm)] - w[("paper", "base8")]) - (w[("leak_free", arm)] - w[("leak_free", "base8")])
        out["paper_minus_leak_free_gain"][arm] = corrected_resampled_ttest(dd, n_tr, n_te)
    out["summary"] = summary.replace({np.nan: None}).to_dict(orient="records")
    (METRICS / "e4.json").write_text(json.dumps(out, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, protocol in zip(axes, ("paper", "leak_free")):
        wide = runs[runs.protocol == protocol].pivot(index="seed", columns="arm", values="acc")
        d = wide["fig5"] - wide["base8"]
        bins = (np.arange(np.floor(d.min() * n_te) - 0.5, np.ceil(d.max() * n_te) + 1.5)) / n_te
        ax.hist(d, bins=bins, color="#4c78a8", edgecolor="white")
        ax.axvline(0, color="k", lw=0.8)
        ax.axvline(d.mean(), color="#e4572e", lw=2, label=f"mean difference {d.mean():+.4f}")
        ax.axvline(REPORTED_GAIN, color="#2a9d8f", lw=2, ls="--", label=f"gain reported in the paper {REPORTED_GAIN:+.4f}")
        ax.set_title(f"{protocol.replace('_', '-')} protocol")
        ax.set_xlabel("accuracy with the paper's 8 features minus accuracy with the 8 original")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("number of 70:30 splits (of 100)")
    fig.suptitle("E4: paired accuracy difference from feature selection across 100 random splits (one bin = one test patient)")
    fig.tight_layout()
    fig.savefig(FIGURES / "e4_paired_difference.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
