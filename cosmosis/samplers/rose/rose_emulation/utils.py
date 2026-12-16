"""
Utility functions for ROSE sampler.

This module contains shared utility functions and constants used across
the ROSE sampler implementation.
"""

import os
import errno
import logging
from typing import Any, Optional

import numpy as np

# Configure logging
logger = logging.getLogger(__name__)

# Save output modes
SAVE_NONE = 0   # Save nothing (not recommended)
SAVE_MODEL = 1  # Save only final trained emulator
SAVE_ALL = 2    # Save all training data, models, and diagnostics

# The RoseSampler of this process. Pool workers can only be sent module-level
# functions, so the functions below find the sampler here instead. Every
# process, including MPI workers, registers its own sampler in
# RoseSampler.config(). Other cosmosis samplers (emcee, nautilus, ...) use the
# same approach with a global pipeline.
_sampler = None


def set_sampler(sampler: Any) -> None:
    """Register the RoseSampler of this process (called from config())."""
    global _sampler
    _sampler = sampler


def get_sampler(model_path: Any = None, ensure_emulator: bool = True) -> Any:
    """Return the RoseSampler of this process.

    If ``ensure_emulator`` is set, first make sure this process holds the
    emulator stored at ``model_path`` (see :func:`_ensure_emulator`).
    """
    if _sampler is None:
        raise RuntimeError("No RoseSampler registered; RoseSampler.config() should do this")
    if ensure_emulator:
        _ensure_emulator(_sampler, model_path)
    return _sampler

# Value for the signed log norm transform
# optimised for 3x2pt with C_ell ~1e-11-1e-9
SIGNED_LOG_NORM_TRANSFORM_SCALE = 1e-7  #1e-10

def parse_bool_flag(raw: Any, option_name: str) -> bool:
    """Parse a T/F style ini value (global or one likelihood's) to a bool."""
    if raw is None:
        return False
    if isinstance(raw, bool):
        return raw
    s = str(raw).strip().lower()
    if s in ("", "none", "f", "false", "0", "off", "no"):
        return False
    if s in ("t", "true", "1", "on", "yes", "3x2pt", "s8_3x2pt"):
        return True
    raise ValueError(f"Unknown {option_name} value '{raw}'. Use T or F.")


def _ensure_emulator(sampler: Any, model_path: Optional[str]) -> None:
    """Make sure this process has the emulator the master is currently using.

    In MPI runs only the master process executes the training loop, so the
    worker processes never see the master's in-memory emulator updates (there
    is no broadcast). Each worker therefore loads the emulator lazily from disk.

    Because the master retrains the emulator every iteration -- and, when
    ``kl_convergence = T``, again during the final-stage holdout retrain loop --
    a worker that loaded an emulator once must *reload* it whenever
    the master moves on to a new model. ``sampler.emulators.loaded_path``
    records the path this process last loaded, and it reloads whenever the
    requested ``model_path`` differs from it.

    ``model_path`` is the per-iteration model directory for from-scratch
    runs, or ``None`` for a pre-trained emulator (which then loads
    ``load_emu_filename``).
    """
    if sampler.emulated is None:
        logger.warning("The emulated pipeline is not set up yet; setting it up now")
        sampler.setup_emulation()
    elif sampler.emulators.loaded_path == model_path:
        return
    else:
        logger.info(
            f"Emulator on this process is out of date (had {sampler.emulators.loaded_path!r}, need {model_path!r}); reloading",
        )
    sampler.emulators.load(model_path)
    sampler.emulators.loaded_path = model_path


def mkdir(path: str) -> None:
    """Ensure that all the components in the `path` exist in the file system.
    
    Args:
        path: Directory path to create
        
    Raises:
        ValueError: If path conflicts with existing files or directory structure
    """
    # Avoid trying to make an empty path
    if not path.strip():
        return
        
    try:
        os.makedirs(path, exist_ok=True)
    except OSError as error:
        if error.errno == errno.EEXIST:
            if not os.path.isdir(path):
                raise ValueError(f"Tried to create directory {path} but file with same name exists")
        elif error.errno == errno.ENOTDIR:
            raise ValueError(f"Tried to create directory {path} but part of path exists as a file")
        else:
            raise ValueError(f"Failed to create directory {path}: {error}")


def log_probability_function(u: np.ndarray, tempering: float, model_path: Optional[str] = None):
    """Log probability function using emulated pipeline.
    
    Args:
        u: Parameter vector in unit hypercube [0,1]^ndim
        tempering: Tempering factor to apply to posterior (0 < tempering <= 1)
                  Lower values flatten the likelihood for better exploration
        model_path: Directory of the emulator the master is currently using.
                  Passed so worker processes load/reload the matching emulator
                  (see :func:`_ensure_emulator`). ``None`` for a pre-trained run.

    Returns:
        Tuple of (tempered_posterior, (prior, extra_parameters))
        Returns (-inf, (-inf, [nan, ...])) if parameters are outside prior bounds
    """
    sampler = get_sampler(model_path)
    try:
        # Transform from unit hypercube to physical parameter space
        p = sampler.pipeline.denormalize_vector_from_prior(u)
    except ValueError:
        # Parameters outside prior bounds
        return (-np.inf, (-np.inf, [np.nan for i in range(sampler.pipeline.number_extra)]))
    r = sampler.emulated.run(p)
    return tempering * r.post, (r.prior, r.extra)

def log_probability_function_nautilus(p, model_path=None):
    sampler = get_sampler(model_path)
    r = sampler.emulated.run(p)
    # The prior is applied by prior_transform, so nautilus samples
    # likelihood x prior; post = like + prior is formed afterwards.
    log_prob, blobs = r.like, (r.prior, r.extra)
    # Flatten blobs to match cosmosis nautilus format
    if blobs is None:
        return log_prob
    elif isinstance(blobs, (int, float)):
        return log_prob, blobs
    elif isinstance(blobs, tuple):
        # Flatten the tuple to scalars only
        flattened = []
        for item in blobs:
            if np.isscalar(item):
                flattened.append(item)
            else:
                # Flatten arrays
                flattened.extend(np.atleast_1d(item).flatten())
        return log_prob, tuple(flattened)
    else:
        # Convert other types to scalar
        return log_prob, float(blobs)

def import_jax():
    """Import JAX without disturbing NumPy's global random state.

    The first ``import jax`` in a process draws from NumPy's global random
    generator, which ROSE uses for its training sets and network training.
    Without this, results would depend on when JAX happened to be imported,
    and a resumed run would not match an uninterrupted one. Call this before
    any lazy import of jax, optax or numpyro.
    """
    state = np.random.get_state()
    try:
        import jax  # noqa: F401
    finally:
        np.random.set_state(state)


def prior_transform(p, model_path=None):
    sampler = get_sampler(model_path)
    return sampler.pipeline.denormalize_vector_from_prior(p)

