"""
Kullback-Leibler divergence estimates between sets of samples.

ROSE uses these to see whether its posterior is still changing between
rounds and between emulators. Two estimators are used, both symmetrized
(Jeffreys) as ``(KL(a||b) + KL(b||a)) / 2``:

* Gaussian: fit a (weighted) mean and covariance to each sample set and use
  the closed-form KL between the two Gaussians.
* k-nearest-neighbour: the Wang, Kulkarni & Verdu (2009) estimator, which
  makes no Gaussian assumption, on whitened equal-weight samples.

Everything here is plain functions of arrays. The random subsampling uses
NumPy's global random state.
"""

import logging
from typing import Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

NAN = float("nan")


def gaussian_kl(mean0: np.ndarray, cov0: np.ndarray,
                mean1: np.ndarray, cov1: np.ndarray) -> float:
    """Closed-form KL divergence KL(N0 || N1) between two Gaussians."""
    d = len(mean0)
    cov1_inv = np.linalg.pinv(cov1)
    diff = mean1 - mean0
    trace_term = np.trace(cov1_inv @ cov0)
    quad_term = diff @ cov1_inv @ diff
    _, logdet0 = np.linalg.slogdet(cov0)
    _, logdet1 = np.linalg.slogdet(cov1)
    return float(0.5 * (trace_term - d + quad_term + (logdet1 - logdet0)))


def symmetric_gaussian_kl(mean_a, cov_a, mean_b, cov_b) -> float:
    return 0.5 * (gaussian_kl(mean_a, cov_a, mean_b, cov_b)
                  + gaussian_kl(mean_b, cov_b, mean_a, cov_a))


def weighted_moments(theta: np.ndarray, logw: np.ndarray):
    """Return ``(mean, cov, ess)`` of ``theta`` under self-normalized weights.

    None if there are too few samples with finite weights.
    """
    logw = np.asarray(logw, dtype=float)
    finite = np.isfinite(logw)
    if finite.sum() < theta.shape[1] + 1:
        return None
    theta = theta[finite]
    logw = logw[finite]
    logw -= np.max(logw)
    w = np.exp(logw)
    w_sum = w.sum()
    if not np.isfinite(w_sum) or w_sum <= 0:
        return None
    w /= w_sum
    ess = 1.0 / np.sum(w ** 2)
    mean = w @ theta
    diff = theta - mean
    cov = (diff * w[:, None]).T @ diff
    denom = 1.0 - np.sum(w ** 2)
    if denom > 0:
        cov /= denom
    cov += np.eye(cov.shape[0]) * 1e-12
    return mean, cov, ess


def resample_equal_weight(chain: np.ndarray, logw: np.ndarray,
                          cov: np.ndarray, n_sub: int) -> np.ndarray:
    """Equal-weight subsample of a weighted chain, for the k-NN estimator.

    Weighted chains are resampled with replacement, with a little jitter so
    that repeated samples are not at zero distance.
    """
    finite = np.isfinite(logw)
    weighted = bool(finite.any() and np.ptp(logw[finite]) > 0)
    n_sub = min(n_sub, len(chain))
    if not weighted:
        idx = np.random.choice(len(chain), size=n_sub, replace=False)
        return chain[idx]

    w = logw - np.max(logw[finite])
    w = np.where(np.isfinite(w), np.exp(w), 0.0)
    w_sum = w.sum()
    if w_sum <= 0 or not np.isfinite(w_sum):
        idx = np.random.choice(len(chain), size=n_sub, replace=False)
        return chain[idx]

    idx = np.random.choice(len(chain), size=n_sub, replace=True, p=w / w_sum)
    samples = chain[idx].astype(float)
    jitter_scale = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    jitter_scale = np.where(jitter_scale > 0, jitter_scale, 1.0)
    return samples + np.random.normal(size=samples.shape) * (1e-3 * jitter_scale)


def chain_kl(chain_a: np.ndarray, chain_b: np.ndarray, param_indices: Sequence[int],
             logw_a: Optional[np.ndarray] = None, logw_b: Optional[np.ndarray] = None,
             n_samples: int = 2000, k: int = 3,
             debias: bool = True) -> Tuple[float, float, float]:
    """Gaussian and k-NN Jeffreys KL between two (weighted) chains.

    Only the parameters in ``param_indices`` are used. Returns
    ``(kl_gaussian, kl_knn, smaller effective sample size)``, NaN if either
    chain is too small.
    """
    chain_a = np.asarray(chain_a, dtype=float)
    chain_b = np.asarray(chain_b, dtype=float)
    n_a, n_b = len(chain_a), len(chain_b)
    if n_a < 2 or n_b < 2:
        return NAN, NAN, NAN
    logw_a = _weights_or_zeros(logw_a, n_a)
    logw_b = _weights_or_zeros(logw_b, n_b)

    idx = np.asarray(param_indices, dtype=int)
    a = chain_a[:, idx]
    b = chain_b[:, idx]
    moments_a = weighted_moments(a, logw_a)
    moments_b = weighted_moments(b, logw_b)
    if moments_a is None or moments_b is None:
        return NAN, NAN, NAN
    mean_a, cov_a, ess_a = moments_a
    mean_b, cov_b, ess_b = moments_b
    kl_gauss = symmetric_gaussian_kl(mean_a, cov_a, mean_b, cov_b)
    n_sub = min(int(n_samples), n_a, n_b)
    samp_a = resample_equal_weight(a, logw_a, cov_a, n_sub)
    samp_b = resample_equal_weight(b, logw_b, cov_b, n_sub)
    kl_knn = knn_kl_symmetric(samp_a, samp_b, k=k, debias=debias)
    return float(kl_gauss), float(kl_knn), float(min(ess_a, ess_b))


def _weights_or_zeros(logw: Optional[np.ndarray], n: int) -> np.ndarray:
    if logw is None or len(logw) != n:
        return np.zeros(n, dtype=float)
    return np.asarray(logw, dtype=float)


def importance_gaussian_kl(theta: np.ndarray, logp_a: np.ndarray, logq: np.ndarray,
                           logp_b: np.ndarray) -> Tuple[float, float]:
    """Symmetrized Gaussian KL between two posteriors known only up to
    importance weights on common samples ``theta`` drawn from ``q``.

    Returns ``(kl, smaller effective sample size)``; ``(inf, 0)`` if the
    weights are unusable.
    """
    moments_a = weighted_moments(theta, logp_a - logq)
    moments_b = weighted_moments(theta, logp_b - logq)
    if moments_a is None or moments_b is None:
        return float("inf"), 0.0
    mean_a, cov_a, ess_a = moments_a
    mean_b, cov_b, ess_b = moments_b
    kl_sym = symmetric_gaussian_kl(mean_a, cov_a, mean_b, cov_b)
    min_ess = min(ess_a, ess_b)
    if min_ess < 50:
        logger.warning(
            f"Low effective sample size ({min_ess:.0f}) in KL importance reweighting; "
            "the KL estimate may be noisy.",
        )
    return float(kl_sym), float(min_ess)


def _knn_distances(query: np.ndarray, reference: np.ndarray, k: int,
                   exclude_self: bool) -> np.ndarray:
    """Distance from each ``query`` point to its ``k``-th neighbour in ``reference``.

    When ``exclude_self`` is True the query points are assumed to be a subset of
    ``reference`` (self-distances of zero are discarded), so the k-th neighbour
    is found among the remaining points.
    """
    from scipy.spatial import cKDTree
    n_needed = k + 1 if exclude_self else k
    dist, _ = cKDTree(reference).query(query, k=n_needed)
    dist = np.asarray(dist, dtype=float)
    # query() returns a 1D array when n_needed == 1; make it (n, 1).
    if dist.ndim == 1:
        dist = dist[:, None]
    return dist[:, -1]


def knn_kl_divergence(x: np.ndarray, y: np.ndarray, k: int = 1) -> float:
    """Sample-based estimate of KL(P || Q) from samples ``x``~P and ``y``~Q.

    Implements the k-nearest-neighbour estimator of Wang, Kulkarni & Verdu
    (2009), "Divergence estimation for multidimensional densities via
    k-nearest-neighbor distances":

        KL(P||Q) ~= (d / n) * sum_i log(nu_k(i) / rho_k(i)) + log(m / (n - 1))

    where ``rho_k(i)`` is the distance from ``x_i`` to its k-th neighbour within
    ``x`` (excluding itself) and ``nu_k(i)`` is the distance from ``x_i`` to its
    k-th neighbour in ``y``.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    y = np.atleast_2d(np.asarray(y, dtype=float))
    n, d = x.shape
    m = y.shape[0]
    if n < k + 1 or m < k:
        return NAN

    rho = _knn_distances(x, x, k, exclude_self=True)
    nu = _knn_distances(x, y, k, exclude_self=False)
    valid = (rho > 0) & (nu > 0) & np.isfinite(rho) & np.isfinite(nu)
    if valid.sum() < 1:
        return NAN
    rho = rho[valid]
    nu = nu[valid]
    return float((d / rho.size) * np.sum(np.log(nu / rho)) + np.log(m / (n - 1.0)))


def _whiten_pair(sample_a: np.ndarray, sample_b: np.ndarray):
    """Whiten two sample sets with the pooled covariance (Mahalanobis metric).

    Cosmological posteriors are strongly correlated; full whitening puts all
    directions on an equal footing for the nearest-neighbour distances.
    """
    a = np.atleast_2d(np.asarray(sample_a, dtype=float))
    b = np.atleast_2d(np.asarray(sample_b, dtype=float))
    pooled = np.vstack([a, b])
    cov = np.atleast_2d(np.cov(pooled, rowvar=False))
    cov = cov + np.eye(cov.shape[0]) * 1e-12
    try:
        # L L^T = cov  =>  whitened = L^{-1} x
        chol = np.linalg.cholesky(cov)
        return np.linalg.solve(chol, a.T).T, np.linalg.solve(chol, b.T).T
    except np.linalg.LinAlgError:
        scale = np.std(pooled, axis=0)
        scale = np.where(scale > 0, scale, 1.0)
        return a / scale, b / scale


def _knn_kl_raw_symmetric(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """Symmetrized k-NN KL on already-whitened samples (no debiasing)."""
    kl_ab = knn_kl_divergence(a, b, k=k)
    kl_ba = knn_kl_divergence(b, a, k=k)
    if not (np.isfinite(kl_ab) and np.isfinite(kl_ba)):
        return NAN
    return float(max(0.0, 0.5 * (kl_ab + kl_ba)))


def _knn_self_kl_null(samples: np.ndarray, k: int) -> float:
    """Same-distribution null k-NN KL from a random 50/50 split of ``samples``.

    For identical distributions the estimator is biased *positive* in finite
    samples; this estimates that floor so it can be subtracted.
    """
    n = len(samples)
    if n < 2 * (k + 1):
        return 0.0
    idx = np.random.permutation(n)
    half = n // 2
    return _knn_kl_raw_symmetric(samples[idx[:half]], samples[idx[half:]], k)


def knn_kl_symmetric(sample_a: np.ndarray, sample_b: np.ndarray,
                     k: int = 3, debias: bool = True) -> float:
    """Symmetrized (Jeffreys) k-NN KL divergence between two sample sets.

    1. Whiten both clouds with the pooled covariance.
    2. Compute the raw symmetrized Wang–Kulkarni–Verdú KL.
    3. If ``debias``, subtract the average same-distribution null KL of each
       cloud, removing most of the positive finite-sample bias.
    """
    a = np.atleast_2d(np.asarray(sample_a, dtype=float))
    b = np.atleast_2d(np.asarray(sample_b, dtype=float))
    if a.shape[1] != b.shape[1]:
        return NAN

    a, b = _whiten_pair(a, b)
    kl_raw = _knn_kl_raw_symmetric(a, b, k)
    if not np.isfinite(kl_raw):
        return NAN
    if not debias:
        return float(kl_raw)

    nulls = [v for v in (_knn_self_kl_null(a, k), _knn_self_kl_null(b, k)) if np.isfinite(v)]
    if nulls:
        kl_raw = kl_raw - sum(nulls) / len(nulls)
    return float(max(0.0, kl_raw))
