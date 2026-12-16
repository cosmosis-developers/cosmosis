"""
Running the full (slow) pipeline, and pulling out what ROSE emulates.

What is emulated for each likelihood is either its ``data_vector/NAME_theory``
value (whole-pipeline emulation, the default) or one of the user's ``keys``
(partial emulation, with ``last_emulated_module``). Either way it is a dict
from a name to a 1D array; ROSE trains one emulator per entry.
"""

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .utils import get_sampler

logger = logging.getLogger(__name__)


@dataclass
class PointResult:
    """The full pipeline at one parameter point: what a training point needs."""
    like: float
    prior: float
    post: float
    # The emulated quantities, by likelihood name
    theory: Dict[str, np.ndarray]


@dataclass
class FiducialResult:
    """The full pipeline at one point, with what is needed to set up emulation.

    ``data`` and ``inv_cov`` only have entries for likelihoods whose
    ``NAME_data`` and ``NAME_inverse_covariance`` values were found.
    """
    like: float
    theory: Dict[str, np.ndarray]
    data: Dict[str, np.ndarray]
    inv_cov: Dict[str, np.ndarray]
    # Per-element standard deviations, by likelihood name
    errors: Dict[str, np.ndarray]
    block: Any


def _emulated_quantities(block: Any, keys: Sequence[Tuple[str, str]]) -> Dict[str, np.ndarray]:
    """The values ROSE emulates, keyed by likelihood name.

    With ``keys`` set, each ``(section, name)`` is one entry, keyed by name.
    Otherwise each ``data_vector/NAME_theory`` is one, keyed by ``NAME``, in
    the order they are in the block.
    """
    theory: Dict[str, np.ndarray] = {}
    if keys:
        for section, key in keys:
            value = block[section, key]
            if isinstance(value, (int, float)):
                theory[key] = np.array([value])
            else:
                theory[key] = np.asarray(value)
    else:
        for section, key in block.keys(section="data_vector"):
            if key.endswith("_theory"):
                theory[key[: -len("_theory")]] = np.asarray(block[section, key])
    return theory


def evaluate_point(pipeline: Any, keys: Sequence[Tuple[str, str]],
                   p: np.ndarray) -> Optional[PointResult]:
    """Run the full pipeline at ``p``; None if it failed."""
    r = pipeline.run_results(p)
    if r.block is None:
        logger.warning(f"Pipeline execution failed for parameters: {p}")
        return None
    return PointResult(
        like=r.like, prior=r.prior, post=r.post,
        theory=_emulated_quantities(r.block, keys),
    )


def evaluate_fiducial(pipeline: Any, keys: Sequence[Tuple[str, str]],
                      error_keys: Sequence[Tuple[str, str]],
                      p: np.ndarray) -> FiducialResult:
    """Run the full pipeline at ``p`` and collect the data vectors,
    inverse covariances and errors of each emulated quantity."""
    r = pipeline.run_results(p)
    block = r.block
    if block is None:
        raise ValueError(f"The full pipeline failed at the parameters {p}")
    theory = _emulated_quantities(block, keys)
    data: Dict[str, np.ndarray] = {}
    inv_cov: Dict[str, np.ndarray] = {}
    errors: Dict[str, np.ndarray] = {}

    if keys:
        if error_keys:
            for (_, out_key), (sec, err_key) in zip(keys, error_keys):
                errors[out_key] = np.asarray(block[sec, err_key])
        else:
            for name, d in theory.items():
                errors[name] = np.ones_like(d)
    else:
        for name in theory:
            try:
                covmat = block["data_vector", name + "_covariance"]
                errors[name] = np.sqrt(np.diag(covmat))
                inv_cov[name] = block["data_vector", name + "_inverse_covariance"]
                data[name] = block["data_vector", name + "_data"]
            except KeyError as e:
                logger.warning(f"Missing covariance data for {name}: {e}")
                errors[name] = np.ones_like(theory[name])

    return FiducialResult(r.like, theory, data, inv_cov, errors, block)


def _evaluate_point_on_worker(p: np.ndarray) -> Optional[PointResult]:
    """:func:`evaluate_point` with this process's sampler; module-level so
    that it can be sent to pool workers."""
    sampler = get_sampler(ensure_emulator=False)
    return evaluate_point(sampler.pipeline, sampler.settings.emulation.keys, p)


def evaluate_points(sampler: Any, points: np.ndarray) -> List[Optional[PointResult]]:
    """Run the full pipeline at each of ``points``, using the pool if there is one."""
    if sampler.pool:
        return sampler.pool.map(_evaluate_point_on_worker, points)
    keys = sampler.settings.emulation.keys
    return [evaluate_point(sampler.pipeline, keys, p) for p in points]
