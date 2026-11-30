"""Imputers used in the project. Missing values are encoded as NaN.

All classes follow the scikit-learn fit / transform convention so that they
can be fit on the training fold only and then applied to the held-out fold.

SVDImputer : iterative SVD completion, hard rank truncation ("hard-impute")
             and/or soft singular-value thresholding ("Soft-Impute").
EMImputer  : maximum-likelihood multivariate Gaussian fit by the EM
             algorithm, imputing with the conditional mean.
ScaledKNNImputer : k-nearest-neighbour imputation on standardized features.
"""
import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer


def missing_patterns(miss):
    """Group rows by missingness pattern. Yields (pattern_bool, row_indices)."""
    uniq, inv = np.unique(miss, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    for k, pat in enumerate(uniq):
        yield pat, np.where(inv == k)[0]


class SVDImputer(BaseEstimator, TransformerMixin):
    """Iterative SVD imputation (hard-impute and Soft-Impute).

    1. Fill missing entries with the column means.
    2. Compute the SVD of the filled matrix and shrink its singular values:
       keep only the first `rank` of them (hard truncation) and/or subtract
       lambda from each and floor at zero (soft thresholding, the Soft-Impute
       algorithm of Mazumder, Hastie and Tibshirani 2010).
    3. Replace only the missing entries with the shrunken reconstruction.
    4. Repeat 2-3 until the filled matrix stops changing.

    rank        : number of singular values kept; None keeps all of them.
    shrink      : lambda as a fraction of the largest singular value of the
                  mean-filled matrix. 0 gives pure hard truncation.
    standardize : False works on the raw matrix (the literal project plan);
                  True z-scores each column with its observed mean / sd first,
                  so that no single feature dominates the Frobenius objective.

    At convergence the fitted matrix equals Zc A with A = V diag(d_i / s_i) V^T
    (d = shrunken singular values). A new row z is therefore completed by
    solving the same fixed-point equation with A held fixed:
        (I - A_MM) z_M = A_MO z_O      (M = missing, O = observed coordinates)
    which for hard truncation is least squares onto the learned row space.
    """

    def __init__(self, rank=2, standardize=True, shrink=0.0, max_iter=2000, tol=1e-7, clip=True):
        self.rank = rank
        self.standardize = standardize
        self.shrink = shrink
        self.max_iter = max_iter
        self.tol = tol
        self.clip = clip

    def _shrunk(self, s):
        d = np.maximum(s - self.lambda_, 0.0)
        if self.rank is not None:
            d[self.rank:] = 0.0
        return d

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        miss = np.isnan(X)
        self.lo_, self.hi_ = np.nanmin(X, axis=0), np.nanmax(X, axis=0)
        if self.standardize:
            self.center_ = np.nanmean(X, axis=0)
            scale = np.nanstd(X, axis=0)
            scale[scale == 0] = 1.0
            self.scale_ = scale
        else:
            self.center_ = np.zeros(X.shape[1])
            self.scale_ = np.ones(X.shape[1])
        Z = (X - self.center_) / self.scale_
        self.fill_ = np.nanmean(Z, axis=0)
        Zf = np.where(miss, self.fill_, Z)
        self.lambda_ = self.shrink * np.linalg.svd(Zf, compute_uv=False)[0]
        self.converged_ = False
        for it in range(1, self.max_iter + 1):
            U, s, Vt = np.linalg.svd(Zf, full_matrices=False)
            Zhat = (U * self._shrunk(s)) @ Vt
            Znew = np.where(miss, Zhat, Z)
            change = np.linalg.norm(Znew - Zf) / max(np.linalg.norm(Zf), 1e-12)
            Zf = Znew
            if change < self.tol:
                self.converged_ = True
                break
        self.n_iter_ = it
        if not self.converged_:
            warnings.warn(f"SVDImputer(rank={self.rank}, shrink={self.shrink}) did not converge in "
                          f"{self.max_iter} iterations (last relative change {change:.2e})", RuntimeWarning)
        U, s, Vt = np.linalg.svd(Zf, full_matrices=False)
        d = self._shrunk(s)
        self.singular_values_ = s
        self.shrunk_singular_values_ = d
        self.effective_rank_ = int((d > 0).sum())
        self.components_ = Vt[d > 0]
        ratio = np.divide(d, s, out=np.zeros_like(s), where=s > 0)
        self.projector_ = (Vt.T * ratio) @ Vt
        self._train_completed = self._finish(Zf, X, miss)
        return self

    def _finish(self, Zf, X, miss):
        out = Zf * self.scale_ + self.center_
        if self.clip:
            out = np.clip(out, self.lo_, self.hi_)
        return np.where(miss, out, X)

    def fit_transform(self, X, y=None):
        self.fit(X)
        return self._train_completed

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        miss = np.isnan(X)
        Z = (X - self.center_) / self.scale_
        out = np.where(miss, self.fill_, Z)
        A = self.projector_
        for pat, rows in missing_patterns(miss):
            if not pat.any():
                continue
            obs = ~pat
            if not obs.any():
                continue  # nothing observed: keep the column-mean fill
            lhs = np.eye(int(pat.sum())) - A[np.ix_(pat, pat)]
            rhs = A[np.ix_(pat, obs)] @ Z[np.ix_(rows, obs)].T
            sol, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
            out[np.ix_(rows, pat)] = sol.T
        return self._finish(out, X, miss)


class EMImputer(BaseEstimator, TransformerMixin):
    """Gaussian maximum-likelihood imputation via the EM algorithm.

    Model: rows are i.i.d. N(mu, Sigma) and values are missing at random.
    E-step: for each row, the conditional mean and covariance of the missing
            block given the observed block under the current (mu, Sigma).
    M-step: update mu and Sigma from the expected sufficient statistics.
    The observed-data log-likelihood is recorded at every iteration
    (loglik_) and must be non-decreasing.

    log_cols: indices of strictly positive, right-skewed columns that are
    log-transformed before fitting so the Gaussian assumption is more
    reasonable. Imputed values are mapped back with exp.
    """

    def __init__(self, max_iter=1000, tol=1e-8, log_cols=None, clip=True):
        self.max_iter = max_iter
        self.tol = tol
        self.log_cols = log_cols
        self.clip = clip

    def _forward(self, X):
        Z = np.array(X, dtype=float, copy=True)
        for j in (self.log_cols or []):
            Z[:, j] = np.log(Z[:, j])
        return Z

    def _backward(self, Z):
        X = Z.copy()
        for j in (self.log_cols or []):
            X[:, j] = np.exp(X[:, j])
        return X

    def _e_step(self, Z, groups, mu, Sigma, accumulate):
        """Conditional-mean completion; optionally accumulate sufficient stats."""
        n, p = Z.shape
        Zhat = Z.copy()
        ll = 0.0
        S2 = np.zeros((p, p))
        for pat, rows in groups:
            obs = ~pat
            m = len(rows)
            if obs.any():
                Soo = Sigma[np.ix_(obs, obs)]
                cf = cho_factor(Soo, lower=True)
                d = Z[np.ix_(rows, obs)] - mu[obs]
                sol = cho_solve(cf, d.T).T  # rows of Soo^{-1} d
                logdet = 2.0 * np.sum(np.log(np.diag(cf[0])))
                ll += -0.5 * (m * (obs.sum() * np.log(2 * np.pi) + logdet) + np.sum(d * sol))
                if pat.any():
                    Smo = Sigma[np.ix_(pat, obs)]
                    Zhat[np.ix_(rows, pat)] = mu[pat] + sol @ Smo.T
                    if accumulate:
                        C = Sigma[np.ix_(pat, pat)] - Smo @ cho_solve(cf, Smo.T)
                        S2[np.ix_(pat, pat)] += m * C
            else:
                Zhat[rows] = mu
                if accumulate:
                    S2 += m * Sigma
        if accumulate:
            S2 += Zhat.T @ Zhat
        return Zhat, ll, S2

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_, self.hi_ = np.nanmin(X, axis=0), np.nanmax(X, axis=0)
        Z = self._forward(X)
        n, p = Z.shape
        miss = np.isnan(Z)
        groups = list(missing_patterns(miss))
        mu = np.nanmean(Z, axis=0)
        Sigma = np.diag(np.nanvar(Z, axis=0))
        self.loglik_ = []
        self.converged_ = False
        for it in range(1, self.max_iter + 1):
            Zhat, ll, S2 = self._e_step(Z, groups, mu, Sigma, accumulate=True)
            self.loglik_.append(ll)
            if it > 1 and abs(ll - self.loglik_[-2]) <= self.tol * abs(self.loglik_[-2]):
                self.converged_ = True
                break
            mu = Zhat.mean(axis=0)
            Sigma = S2 / n - np.outer(mu, mu)
            Sigma = (Sigma + Sigma.T) / 2.0
        self.n_iter_ = it
        if not self.converged_:
            warnings.warn(f"EMImputer did not converge in {self.max_iter} iterations", RuntimeWarning)
        self.mean_, self.cov_ = mu, Sigma
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        miss = np.isnan(X)
        Z = self._forward(X)
        groups = list(missing_patterns(miss))
        Zhat, _, _ = self._e_step(Z, groups, self.mean_, self.cov_, accumulate=False)
        out = self._backward(Zhat)
        if self.clip:
            out = np.clip(out, self.lo_, self.hi_)
        return np.where(miss, out, X)


class ScaledKNNImputer(BaseEstimator, TransformerMixin):
    """k-nearest-neighbour imputation after z-scoring with observed statistics."""

    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.center_ = np.nanmean(X, axis=0)
        scale = np.nanstd(X, axis=0)
        scale[scale == 0] = 1.0
        self.scale_ = scale
        self.knn_ = KNNImputer(n_neighbors=self.n_neighbors).fit((X - self.center_) / self.scale_)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        out = self.knn_.transform((X - self.center_) / self.scale_) * self.scale_ + self.center_
        return np.where(np.isnan(X), out, X)
