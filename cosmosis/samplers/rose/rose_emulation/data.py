"""
The two kinds of data ROSE passes between rounds: sets of full-pipeline
evaluations (:class:`PointSet`, used for the training and test sets) and
chains from sampling the emulated posterior (:class:`Chain`).

Both are treated as immutable: methods return new objects rather than
changing the arrays of existing ones, so a chain or set can be kept and
compared later without copying.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


@dataclass
class PointSet:
    """Points at which the full pipeline was run, and what it gave there."""
    # Physical parameters and the same points in the prior unit cube, (n, ndim)
    theta: np.ndarray
    unit: np.ndarray
    likes: np.ndarray
    priors: np.ndarray
    posts: np.ndarray

    # The emulated quantities, by likelihood name, each (n, size)
    data_vectors: Dict[str, np.ndarray]

    # How many of the points were added in each round
    points_per_iteration: np.ndarray

    def __len__(self) -> int:
        return len(self.theta)

    @classmethod
    def empty(cls, ndim: int, sizes: Dict[str, int]) -> "PointSet":
        return cls(
            theta=np.empty((0, ndim)),
            unit=np.empty((0, ndim)),
            likes=np.array([]),
            priors=np.array([]),
            posts=np.array([]),
            data_vectors={name: np.empty((0, size)) for name, size in sizes.items()},
            points_per_iteration=np.array([], dtype=int),
        )

    @classmethod
    def from_results(cls, results: Sequence[Any], theta: np.ndarray,
                     unit: np.ndarray) -> Optional["PointSet"]:
        """The points whose pipeline evaluation succeeded, as one round.

        ``results`` are :class:`~.evaluation.PointResult` objects or None for
        failures. Returns None if every evaluation failed.
        """
        ok = np.array([r is not None for r in results], dtype=bool)
        valid = [r for r in results if r is not None]
        if not valid:
            return None
        names = list(valid[0].theory.keys())
        return cls(
            theta=theta[ok],
            unit=unit[ok],
            likes=np.array([r.like for r in valid]),
            priors=np.array([r.prior for r in valid]),
            posts=np.array([r.post for r in valid]),
            data_vectors={
                name: np.array([np.asarray(r.theory[name]) for r in valid])
                for name in names
            },
            points_per_iteration=np.array([len(valid)]),
        )

    def subset(self, mask: np.ndarray,
               points_per_iteration: Optional[np.ndarray] = None) -> "PointSet":
        """The points selected by ``mask``.

        ``points_per_iteration`` is kept unless a new one is given.
        """
        return PointSet(
            theta=self.theta[mask],
            unit=self.unit[mask],
            likes=self.likes[mask],
            priors=self.priors[mask],
            posts=self.posts[mask],
            data_vectors={name: v[mask] for name, v in self.data_vectors.items()},
            points_per_iteration=(
                self.points_per_iteration if points_per_iteration is None
                else points_per_iteration
            ),
        )

    def extend(self, other: "PointSet") -> "PointSet":
        """These points followed by ``other``'s."""
        return PointSet(
            theta=np.vstack([self.theta, other.theta]),
            unit=np.vstack([self.unit, other.unit]),
            likes=np.concatenate([self.likes, other.likes]),
            priors=np.concatenate([self.priors, other.priors]),
            posts=np.concatenate([self.posts, other.posts]),
            data_vectors={
                name: np.vstack([v, other.data_vectors[name]])
                for name, v in self.data_vectors.items()
            },
            points_per_iteration=np.concatenate(
                [self.points_per_iteration, other.points_per_iteration]
            ),
        )

    def npz_entries(self, param_names: List[str], prefix: str = "") -> Dict[str, Any]:
        """Arrays for saving: one per parameter (and its unit-cube value),
        per-likelihood and concatenated features, likelihoods and posteriors."""
        entries: Dict[str, Any] = {}
        for i, param in enumerate(param_names):
            entries[f"{prefix}{param}"] = self.theta[:, i]
            entries[f"{prefix}{param}--norm"] = self.unit[:, i]
        names = list(self.data_vectors.keys())
        for name, block in self.data_vectors.items():
            entries[f"{prefix}features/{name}"] = block
        entries[f"{prefix}features"] = (
            np.concatenate([self.data_vectors[n] for n in names], axis=1)
            if names and all(len(self.data_vectors[n]) for n in names)
            else np.empty((0, 0))
        )
        entries[f"{prefix}likelihood_names"] = names
        return entries


@dataclass
class Chain:
    """Samples of the emulated posterior from one run of a sampler."""
    # Physical parameters and the same samples in the prior unit cube
    theta: np.ndarray
    unit: np.ndarray

    # The untempered log posterior, used to rank samples
    logpost: np.ndarray

    # What the sampler targeted: tempering * log posterior
    tempered_logpost: np.ndarray
    tempering: float

    # Sample weights (zero for equal-weight samplers such as emcee)
    log_weights: np.ndarray

    # For the output file: the log prior and derived parameters of each sample
    priors: Sequence[float] = field(default_factory=list)
    extras: Sequence[Any] = field(default_factory=list)

    # Which sampler made this, and its convergence diagnostics
    sampler: str = ""
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    sampling_time: float = 0.0

    def __len__(self) -> int:
        return len(self.theta)

    def untempered_log_weights(self) -> np.ndarray:
        """Log weights that turn these samples into ones from the untempered posterior."""
        logw = np.asarray(self.log_weights, dtype=float).copy()
        if abs(self.tempering - 1.0) > 1e-12:
            logw = logw + (1.0 - self.tempering) * np.asarray(self.logpost, dtype=float)
        return logw
