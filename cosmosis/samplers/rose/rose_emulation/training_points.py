"""
Choosing where to run the full pipeline, and pruning bad training points.

The first round uses a Latin hypercube over the prior. Later rounds fill the
highest-posterior-density (HPD) region of the previous round's tempered
chain: the chain is ranked by posterior, split into equal-mass shells, and
each shell is filled with volume-uniform Latin-hypercube points inside its
whitened Mahalanobis ellipsoid. Optionally some points have the coordinates
of "weak" parameters redrawn from the prior, to keep exploring them.
"""

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np
import scipy.stats

from .data import Chain, PointSet
from .settings import TrainingSettings

logger = logging.getLogger(__name__)


def _denormalize(pipeline: Any, unit: np.ndarray) -> np.ndarray:
    return np.array([pipeline.denormalize_vector_from_prior(u) for u in unit])


def latin_hypercube_design(pipeline: Any, n: int,
                           seed: Optional[int]) -> Tuple[np.ndarray, np.ndarray]:
    """``(physical, unit)`` Latin hypercube of ``n`` points over the prior."""
    ndim = len(pipeline.varied_params)
    unit = scipy.stats.qmc.LatinHypercube(ndim, seed=seed).random(n=n)
    return _denormalize(pipeline, unit), unit


def credible_region_indices(chain: Chain, fraction: float) -> np.ndarray:
    """Indices of chain samples in its HPD region containing ``fraction``.

    The chain was drawn from the tempered posterior ``q(θ) ∝ π(θ)^T``.
    Ranking by the untempered posterior is equivalent to ranking by the
    tempered one for fixed ``T > 0``, so the top ``fraction`` of samples is
    the tempered highest-posterior-density region.
    """
    logpost = np.asarray(chain.logpost)
    finite = np.isfinite(logpost)
    n_finite = int(finite.sum())
    if n_finite == 0:
        logger.warning(
            "No finite posterior values in chain; using full chain for "
            "credible-region selection."
        )
        return np.arange(len(chain))

    # Rank by posterior (descending) and keep the top fraction.
    order = np.argsort(logpost)[::-1][:n_finite]
    n_region = max(1, int(np.ceil(float(fraction) * n_finite)))
    return order[:n_region]


def hpd_design(chain: Chain, n_select: int, settings: TrainingSettings,
               pipeline: Any, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Draw ``n_select`` ``(physical, unit)`` points in the chain's tempered HPD.

    1. Rank the tempered chain into the HPD (``test_credible_fraction``).
    2. Split that cloud into equal-mass log-posterior shells.
    3. In each shell, draw volume-uniform Latin-hypercube points inside the
       shell's whitened Mahalanobis ellipsoid (clipped to the unit cube).
    """
    ndim = len(pipeline.varied_params)
    if n_select <= 0:
        return np.empty((0, ndim), dtype=float), np.empty((0, ndim), dtype=float)

    region = np.asarray(credible_region_indices(chain, settings.test_credible_fraction), dtype=int)
    if region.size == 0:
        raise RuntimeError("Tempered HPD region is empty; cannot sample training points")

    unit_region = np.asarray(chain.unit[region], dtype=float)
    lp_region = np.asarray(chain.logpost, dtype=float)[region]
    finite = np.isfinite(lp_region) & np.all(np.isfinite(unit_region), axis=1)
    unit_region = unit_region[finite]
    lp_region = lp_region[finite]
    if len(unit_region) < 2:
        raise RuntimeError("Too few finite HPD points to build a whitened volume-LH design")

    ndim = int(unit_region.shape[1])
    min_per_shell = max(ndim + 2, 8)
    nshells = max(1, min(settings.resample_hpd_nshells, n_select,
                         max(1, len(unit_region) // min_per_shell)))
    radius_q = float(settings.resample_hpd_radius_quantile)

    order = np.argsort(lp_region)[::-1]
    shell_orders = [np.asarray(s, dtype=int) for s in np.array_split(order, nshells) if len(s)]
    nshells = len(shell_orders)

    counts = [n_select // nshells] * nshells
    for i in range(n_select % nshells):
        counts[i] += 1

    global_mu, global_L, global_radius = _whitening(unit_region, radius_q=radius_q)

    unit_parts = []
    for s_i, (local_order, n_s) in enumerate(zip(shell_orders, counts)):
        if n_s <= 0:
            continue
        pts = unit_region[local_order]
        if len(pts) >= min_per_shell:
            mu, L, radius = _whitening(pts, radius_q=radius_q)
        else:
            mu = pts.mean(axis=0)
            L, radius = global_L, global_radius
        shell_seed = None if seed is None else int(seed) + 1000 * (s_i + 1)
        unit_parts.append(_volume_uniform_ellipsoid_lh(n_s, mu, L, radius, seed=shell_seed))

    unit = np.clip(np.vstack(unit_parts), 0.0, 1.0)
    if len(unit) < n_select:
        pad = _volume_uniform_ellipsoid_lh(
            n_select - len(unit), global_mu, global_L, global_radius,
            seed=None if seed is None else int(seed) + 7,
        )
        unit = np.clip(np.vstack([unit, pad]), 0.0, 1.0)
    elif len(unit) > n_select:
        unit = unit[:n_select]

    return _denormalize(pipeline, unit), unit


def resample_design(chain: Chain, n_select: int, settings: TrainingSettings,
                    pipeline: Any, round_index: int) -> Tuple[np.ndarray, np.ndarray]:
    """New training points for round ``round_index`` (1 for the first resample).

    Pure HPD fills, unless ``resample_weak_params`` is set: then the round's
    ``resample_hpd_fractions`` entry says what fraction are HPD fills, and
    the rest are HPD fills with the weak parameters' coordinates redrawn from
    a prior Latin hypercube.
    """
    if len(chain) == 0:
        raise RuntimeError(
            "Cannot resample training points: the MCMC chain is empty. "
            "This usually means the sampler converged before the configured "
            "emcee_samples were reached and the burn-in then discarded "
            "everything. Lower emcee_burn or increase emcee_samples."
        )
    ndim = len(pipeline.varied_params)
    weak_idx = list(settings.resample_weak_param_indices)

    fractions = settings.resample_hpd_fractions
    if weak_idx and fractions:
        f_hpd = float(fractions[min(max(round_index - 1, 0), len(fractions) - 1)])
    else:
        f_hpd = 1.0
    n_hpd = min(max(int(round(f_hpd * n_select)), 0), n_select)
    n_exp = n_select - n_hpd

    if 1 <= round_index <= len(settings.tempering):
        T_msg = f" (chain from T={float(settings.tempering[round_index - 1]):g})"
    else:
        T_msg = ""
    seed_base = None if settings.seed is None else int(settings.seed) + int(round_index)

    def seed_plus(k):
        return None if seed_base is None else seed_base + k

    if n_exp == 0 or not weak_idx:
        logger.info(
            f"Selecting {n_select} stratified volume-LH HPD training samples "
            f"({settings.test_credible_fraction:.0%} tempered region, "
            f"nshells={settings.resample_hpd_nshells}){T_msg}"
        )
        return hpd_design(chain, n_select, settings, pipeline, seed=seed_plus(3))

    weak_names = [str(pipeline.varied_params[i]) for i in weak_idx]
    logger.info(
        f"Selecting {n_select} mixed training samples{T_msg}: "
        f"{n_hpd} stratified HPD ({f_hpd:.0%}) + {n_exp} HPD⊕prior on {weak_names}"
    )
    if n_hpd > 0:
        phys_hpd, unit_hpd = hpd_design(chain, n_hpd, settings, pipeline, seed=seed_plus(3))
    else:
        unit_hpd = np.empty((0, ndim), dtype=float)
        phys_hpd = np.empty((0, ndim), dtype=float)

    _, unit_exp = hpd_design(chain, n_exp, settings, pipeline, seed=seed_plus(17))
    weak_u = scipy.stats.qmc.LatinHypercube(len(weak_idx), seed=seed_plus(19)).random(n=n_exp)
    unit_exp = np.asarray(unit_exp, dtype=float).copy()
    for j, dim in enumerate(weak_idx):
        unit_exp[:, dim] = weak_u[:, j]
    phys_exp = _denormalize(pipeline, unit_exp)

    if n_hpd == 0:
        return phys_exp, unit_exp
    return np.vstack([phys_hpd, phys_exp]), np.vstack([unit_hpd, unit_exp])


def _whitening(points: np.ndarray, radius_q: float = 0.95):
    """Return ``(mean, chol, radius)`` for a Mahalanobis ball around ``points``.

    ``chol`` satisfies ``cov ≈ chol @ chol.T``. ``radius`` is the
    ``radius_q`` quantile of Mahalanobis distances of ``points`` to the mean
    (at least a small positive floor).
    """
    pts = np.asarray(points, dtype=float)
    mu = pts.mean(axis=0)
    ndim = pts.shape[1]
    if len(pts) == 1:
        cov = np.eye(ndim) * 1e-4
    else:
        cov = np.cov(pts, rowvar=False)
        if np.ndim(cov) == 0:
            cov = np.array([[float(cov)]])
        cov = np.asarray(cov, dtype=float)
    diag = np.clip(np.diag(cov), 1e-12, None)
    cov = cov + np.eye(ndim) * (1e-8 + 1e-4 * float(np.mean(diag)))
    try:
        chol = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        cov = cov + np.eye(ndim) * 1e-3 * float(np.mean(diag))
        chol = np.linalg.cholesky(cov)

    diff = pts - mu
    try:
        white = np.linalg.solve(chol, diff.T).T
        d = np.linalg.norm(white, axis=1)
    except np.linalg.LinAlgError:
        d = np.linalg.norm(diff, axis=1)
    d = d[np.isfinite(d)]
    radius = 1.0 if d.size == 0 else max(float(np.quantile(d, radius_q)), 1e-3)
    return mu, chol, radius


def _volume_uniform_ellipsoid_lh(n: int, mu: np.ndarray, chol: np.ndarray,
                                 radius: float, seed: Optional[int] = None) -> np.ndarray:
    """Volume-uniform Latin-hypercube samples in a Mahalanobis ball.

    Direction from inverse-normal LH coords (normalized); radius
    ``U^{1/N} * radius`` so the fill is uniform in ellipsoid volume, not on
    the surface.
    """
    if n <= 0:
        return np.empty((0, len(mu)), dtype=float)
    ndim = int(len(mu))
    u = scipy.stats.qmc.LatinHypercube(ndim + 1, seed=seed).random(n=n)
    g = scipy.stats.norm.ppf(np.clip(u[:, :ndim], 1e-8, 1.0 - 1e-8))
    norms = np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    directions = g / norms
    r = (u[:, ndim] ** (1.0 / float(ndim))) * float(radius)
    z = directions * r[:, None]
    return np.asarray(mu, dtype=float) + z @ np.asarray(chol, dtype=float).T


def remove_outliers(training_set: PointSet,
                    settings: TrainingSettings) -> Tuple[PointSet, Optional[Dict[str, Any]]]:
    """Drop early training points with true chi2 far above the last round's.

    Used once, before training the final emulator, when ``remove_outliers``
    is set. With ``chi2_last`` the chi2 values of the most recent round's
    points, points from the first ``outlier_prune_n_early`` rounds with
    ``chi2 > outlier_chi2_factor * max(chi2_last)`` are removed. Later rounds
    are never pruned.

    Returns the pruned training set, and a record of the removed points (or
    None if nothing was removed) to save with the training set.
    """
    n_before = len(training_set)
    if n_before == 0:
        return training_set, None

    ppi = np.asarray(training_set.points_per_iteration, dtype=int)
    if ppi.size < 2 or int(ppi.sum()) != n_before:
        logger.warning(
            f"remove_outliers: points_per_iteration (sum={(int(ppi.sum()) if ppi.size else None)}, n={ppi.size}) inconsistent "
            f"with training size ({n_before}), or fewer than 2 iterations; skipping.",
        )
        return training_set, None

    factor = float(settings.outlier_chi2_factor)
    n_early = min(int(settings.outlier_prune_n_early), len(ppi) - 1)
    if n_early < 1:
        logger.warning("remove_outliers: no early iterations eligible to prune; skipping.")
        return training_set, None

    chi2 = -2.0 * np.asarray(training_set.likes, dtype=float)
    iter_ids = np.repeat(np.arange(len(ppi)), ppi)
    last_chi2 = chi2[iter_ids == len(ppi) - 1]
    if last_chi2.size == 0 or not np.any(np.isfinite(last_chi2)):
        logger.warning("remove_outliers: no finite chi2 in last training iteration; skipping.")
        return training_set, None
    chi2_ref = float(np.nanmax(last_chi2))
    if not np.isfinite(chi2_ref):
        logger.warning("remove_outliers: max(chi2_last) is non-finite; skipping.")
        return training_set, None

    threshold = factor * chi2_ref
    prune = (iter_ids < n_early) & np.isfinite(chi2) & (chi2 > threshold)
    keep = ~prune
    n_keep = int(keep.sum())
    n_pruned = int(prune.sum())
    if n_pruned == 0:
        logger.info(
            f"remove_outliers: no early points exceed chi2 > {factor:g} * "
            f"max(chi2_last)={chi2_ref:.3g} (threshold={threshold:.3g}); "
            f"kept all {n_before}."
        )
        return training_set, None

    ndim = int(training_set.unit.shape[1])
    min_keep = max(ndim + 1, 10)
    if n_keep < min_keep:
        logger.warning(
            f"remove_outliers would leave only {n_keep} training points "
            f"(need >= {min_keep}); skipping prune. Consider raising "
            f"outlier_chi2_factor (now {factor:g})."
        )
        return training_set, None

    pruned = {
        "points": training_set.subset(prune),
        "chi2": chi2[prune],
        "chi2_threshold": threshold,
        "chi2_ref_last_max": chi2_ref,
        "outlier_chi2_factor": factor,
        "outlier_prune_n_early": n_early,
        "points_per_iteration_before_prune": ppi.copy(),
    }
    new_ppi = np.bincount(iter_ids[keep], minlength=len(ppi)).astype(int)
    kept = training_set.subset(keep, points_per_iteration=new_ppi)

    logger.info(
        f"remove_outliers: pruned {n_pruned}/{int(np.sum(ppi[:n_early]))} early points "
        f"(iterations 0..{n_early - 1}) with chi2 > {factor:g} * "
        f"max(chi2_last)={chi2_ref:.3g} (threshold={threshold:.3g}); "
        f"kept {n_keep}/{n_before} total "
        f"(early {int(np.sum(ppi[:n_early]))}->{int(np.sum(new_ppi[:n_early]))}). "
        f"points_per_iteration: {ppi.tolist()} -> {new_ppi.tolist()}. "
        "Stashed outliers for total_training_set.npz."
    )
    return kept, pruned


def save_datasets(path_base: str, training_set: PointSet, test_set: PointSet,
                  pruned: Optional[Dict[str, Any]], param_names, info: Dict[str, Any]) -> None:
    """Save the training and test sets as ``{path_base}/total_{training,testing}_set.npz``.

    ``info`` holds the emulation set-up saved with both (fixed and output
    keys, the fixed vector and the per-likelihood vector sizes).
    """
    logger.info("Saving training and test datasets")
    for name, points in (("training", training_set), ("testing", test_set)):
        entries = points.npz_entries(param_names)
        names = entries["likelihood_names"]
        entries.update({
            "fixed_keys": info["fixed_keys"],
            "fixed_features": info["fixed_features"],
            "output_keys": info["output_keys"],
            "features_size": np.array([info["sizes"][n] for n in names], dtype=int),
            "chi2": points.likes,
            "priors": points.priors,
            "posts": points.posts,
            "points_per_iteration": points.points_per_iteration,
        })
        if name == "training" and pruned is not None:
            entries.update(_pruned_entries(pruned, param_names))
            logger.info(
                f"Including {len(pruned['points'])} pruned outlier "
                "points under pruned/* keys in total_training_set.npz"
            )
        np.savez(f"{path_base}/total_{name}_set.npz", **entries)


def _pruned_entries(pruned: Dict[str, Any], param_names) -> Dict[str, Any]:
    """The removed outliers, under ``pruned/...`` keys."""
    points = pruned["points"]
    entries: Dict[str, Any] = {
        "pruned/chi2": np.asarray(pruned["chi2"], dtype=float),
        "pruned/likes": points.likes,
        "pruned/priors": points.priors,
        "pruned/posts": points.posts,
        "pruned/n_points": np.asarray(len(points)),
        "pruned/chi2_threshold": np.asarray(pruned["chi2_threshold"]),
        "pruned/chi2_ref_last_max": np.asarray(pruned["chi2_ref_last_max"]),
        "pruned/outlier_chi2_factor": np.asarray(pruned["outlier_chi2_factor"]),
        "pruned/outlier_prune_n_early": np.asarray(pruned["outlier_prune_n_early"]),
        "points_per_iteration_before_prune": pruned["points_per_iteration_before_prune"],
    }
    entries.update(points.npz_entries(param_names, prefix="pruned/"))
    return entries
