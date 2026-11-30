"""Numerical checks of the hand-written imputers against known properties.

Run with:  python tests/test_imputers.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from imputers import EMImputer, ScaledKNNImputer, SVDImputer  # noqa: E402


def _mcar(X, rate, rng):
    Xm = X.copy()
    Xm[rng.random(X.shape) < rate] = np.nan
    return Xm


def test_svd_recovers_exact_low_rank():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(300, 2)) @ rng.normal(size=(2, 8))
    Am = _mcar(A, 0.2, rng)
    # One row keeps only 2 observed entries for a rank-2 model, which is the
    # identifiability limit: the iteration is correct but converges slowly
    # there, so the cap is raised and convergence is asserted explicitly.
    imp = SVDImputer(rank=2, standardize=False, clip=False, tol=1e-10, max_iter=100000)
    out = imp.fit_transform(Am)
    assert imp.converged_, "SVD iteration hit max_iter before converging"
    err = np.abs(out - A)[np.isnan(Am)].max()
    assert err < 1e-4, err
    return (f"converged in {imp.n_iter_} iterations; max abs error on missing entries "
            f"of an exact rank-2 matrix: {err:.2e}")


def test_svd_transform_matches_fit_transform():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(200, 3)) @ rng.normal(size=(3, 8)) + 0.1 * rng.normal(size=(200, 8))
    Am = _mcar(A, 0.2, rng)
    imp = SVDImputer(rank=3, standardize=True, clip=False, tol=1e-10, max_iter=5000)
    a = imp.fit_transform(Am)
    b = imp.transform(Am)
    gap = np.abs(a - b).max()
    assert gap < 1e-3, gap
    return f"max gap between in-sample completion and out-of-sample projection: {gap:.2e}"


def test_svd_soft_transform_matches_fit_transform():
    rng = np.random.default_rng(5)
    A = rng.normal(size=(200, 3)) @ rng.normal(size=(3, 8)) + 0.5 * rng.normal(size=(200, 8))
    Am = _mcar(A, 0.2, rng)
    imp = SVDImputer(rank=None, shrink=0.3, standardize=True, clip=False, tol=1e-11, max_iter=20000)
    a = imp.fit_transform(Am)
    b = imp.transform(Am)
    gap = np.abs(a - b).max()
    assert imp.converged_ and gap < 1e-3, gap
    miss = np.isnan(Am)
    hard = SVDImputer(rank=7, standardize=True, clip=False).fit_transform(Am)
    rmse_soft = np.sqrt(np.mean((a - A)[miss] ** 2))
    rmse_hard = np.sqrt(np.mean((hard - A)[miss] ** 2))
    assert rmse_soft < rmse_hard
    return (f"Soft-Impute: in-sample vs out-of-sample gap {gap:.2e}; on noisy low-rank data "
            f"RMSE soft {rmse_soft:.3f} < over-parameterized hard rank-7 {rmse_hard:.3f}")


def test_svd_soft_plateau_below_smallest_singular_value():
    """If lambda is below the smallest singular value of the completed matrix,
    no singular value is zeroed, the fitted matrix is Zc - lambda * U V^T, and
    the fixed point requires (U V^T) to vanish on the missing entries, which
    does not involve lambda. All such lambdas must give the same completion."""
    rng = np.random.default_rng(6)
    A = rng.normal(size=(300, 8)) + rng.normal(size=(300, 1))  # full rank, mildly correlated
    Am = _mcar(A, 0.2, rng)
    fits = []
    for f in (0.05, 0.15):
        imp = SVDImputer(rank=None, shrink=f, standardize=True, clip=False, tol=1e-12, max_iter=50000)
        fits.append((imp.fit_transform(Am), imp))
        assert imp.converged_ and imp.effective_rank_ == 8
    gap = np.abs(fits[0][0] - fits[1][0]).max()
    assert gap < 1e-6, gap
    imp = fits[1][1]
    Z = (fits[1][0] - imp.center_) / imp.scale_
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    resid = np.abs((U @ Vt)[np.isnan(Am)]).max()
    assert resid < 1e-8, resid
    return (f"completions for lambda = 0.05 and 0.15 of s1 differ by {gap:.1e}; "
            f"max |(U V^T)| on missing entries at the fixed point {resid:.1e}")


def test_em_complete_data_is_sample_mle():
    rng = np.random.default_rng(2)
    X = rng.multivariate_normal([1, 2, 3], [[2, .5, 0], [.5, 1, .3], [0, .3, 1.5]], size=500)
    em = EMImputer().fit(X)
    assert np.allclose(em.mean_, X.mean(0))
    assert np.allclose(em.cov_, np.cov(X.T, bias=True))
    return "with no missing data EM returns the sample mean and the 1/n covariance (the Gaussian MLE)"


def test_em_recovers_parameters_and_loglik_monotone():
    rng = np.random.default_rng(3)
    mu = np.array([0.0, 1.0, -1.0, 2.0])
    L = rng.normal(size=(4, 4))
    Sigma = L @ L.T + np.eye(4)
    X = rng.multivariate_normal(mu, Sigma, size=5000)
    Xm = _mcar(X, 0.3, rng)
    em = EMImputer(clip=False).fit(Xm)
    ll = np.array(em.loglik_)
    assert np.all(np.diff(ll) >= -1e-6 * np.abs(ll[:-1])), "log-likelihood decreased"
    mu_err = np.abs(em.mean_ - mu).max()
    cov_err = np.abs(em.cov_ - Sigma).max() / np.abs(Sigma).max()
    assert mu_err < 0.1 and cov_err < 0.1, (mu_err, cov_err)
    # conditional-mean imputation should beat mean imputation on correlated data
    miss = np.isnan(Xm)
    rmse_em = np.sqrt(np.mean((em.transform(Xm) - X)[miss] ** 2))
    rmse_mean = np.sqrt(np.mean((np.where(miss, np.nanmean(Xm, 0), Xm) - X)[miss] ** 2))
    assert rmse_em < rmse_mean
    return (f"EM converged in {em.n_iter_} iterations, log-likelihood non-decreasing; "
            f"max |mu error| {mu_err:.3f}, relative cov error {cov_err:.3f}; "
            f"RMSE EM {rmse_em:.3f} vs mean {rmse_mean:.3f}")


def test_observed_entries_untouched():
    rng = np.random.default_rng(4)
    X = np.abs(rng.normal(size=(150, 6))) + 0.5
    Xm = _mcar(X, 0.25, rng)
    obs = ~np.isnan(Xm)
    for imp in (SVDImputer(rank=2), SVDImputer(rank=2, standardize=False),
                EMImputer(), EMImputer(log_cols=[0, 3]), ScaledKNNImputer()):
        for out in (imp.fit_transform(Xm), imp.transform(Xm)):
            assert not np.isnan(out).any(), type(imp).__name__
            assert np.array_equal(out[obs], Xm[obs]), type(imp).__name__
    return "all imputers return no NaN and leave observed entries bit-for-bit unchanged"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        print(f"PASS {t.__name__}: {t()}")
    print(f"{len(tests)} checks passed")
