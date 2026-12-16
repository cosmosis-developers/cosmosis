"""
MCMC sampling methods for ROSE sampler.

This module contains methods for running MCMC sampling using emcee, nautilus
and NumPyro's NUTS (differentiating through the JAX emulators), and processing
the resulting chains.
"""

import logging
import os
import shutil
from functools import partial
from timeit import default_timer
from typing import Any, Dict, List, Optional

import numpy as np

from .utils import log_probability_function, SAVE_ALL, log_probability_function_nautilus, prior_transform
from . import utils as utils_module
from ....runtime.prior import GaussianPrior, UniformPrior

logger = logging.getLogger(__name__)

s = 1e-7
class RoseSamplingMixin:
    """Mixin class providing MCMC sampling methods for RoseSampler."""
    
    def _get_current_tempering(self) -> float:
        """Get tempering factor for current iteration."""
        if self.iterations < self.max_iterations - 1:
            tempering = self.tempering[self.iterations]
            logger.info(f"Running MCMC with tempering {tempering} (iteration {self.iterations + 1})")
        else:
            tempering = 1.0
            logger.info(f"Running final MCMC without tempering (iteration {self.iterations + 1})")
        
        return tempering

    def _run_emcee_sampling(self, tempering: float) -> float:
        """Run emcee MCMC sampling.

        Returns:
            Wall-clock seconds spent in the MCMC loop only (excludes chain I/O).
        """
        import emcee
        # Ensure emu_pipeline is set up on all processes before MCMC starts
        # This is critical for MPI parallelization where worker processes need
        # access to emu_pipeline for log probability evaluation
        if self.emu_pipeline is None:
            logger.warning("emu_pipeline is None, setting it up now (this should happen in execute())")
            self.compute_fiducial_setup_emu_pipeline()
        
        # Use module-level function (can be pickled for MPI) and pass tempering
        # plus the current emulator model path via args. emcee will call:
        # log_probability_function(u, tempering, model_path). The model path lets
        # worker processes (which never run execute()) load/reload the SAME
        # emulator the master just trained, instead of a stale cached one.
        model_path = self._worker_emu_model_path()
        emcee_sampler = emcee.EnsembleSampler(
            self.emcee_walkers,
            self.ndim,
            log_probability_function,
            args=[tempering, model_path],
            pool=self.pool,
        )
        
        # Get starting positions (emcee samples in unit cube [0,1]^ndim)
        if self.trained_before:
            start_pos = [
                self.pipeline.normalize_vector_to_prior(self.pipeline.randomized_start())
                for _ in range(self.emcee_walkers)
            ]
        else:
            start_pos = self.get_emcee_start()
        
        logger.info(f"Starting MCMC with {len(start_pos)} walkers")
        # Run MCMC
        start_time = default_timer()


        # Track how the average autocorrelation time estimate changes
        index = 0
        autocorr = np.empty(self.emcee_samples)
        tau_all_params = np.empty([int(self.emcee_samples/100),self.ndim])
        old_tau = np.inf
        converged = False
        tau = np.full(self.ndim, np.nan)

        print("Running production...")
        # Sample up to niter steps
        for sample in emcee_sampler.sample(start_pos, iterations=self.emcee_samples, progress=True, store=True):
            # Check convergence (compute tau) every 100 steps
            if emcee_sampler.iteration % 100: continue

            # Compute the autocorrelation time tau
            tau = emcee_sampler.get_autocorr_time(tol=0)
            autocorr[index] = np.mean(tau)
            tau_all_params[index] = tau
            index += 1

            # Check convergence, code stops if converged
            converged = np.all(tau * 50 < emcee_sampler.iteration)
            converged &= np.all(np.abs(old_tau - tau) / tau < 0.01)
            if converged:
                break
            old_tau = tau

        end_time = default_timer()
        time_sampling_s = end_time - start_time
        # Recorded for the end-of-run summary
        self.emcee_convergence = {
            "converged": bool(converged),
            "n_steps": int(emcee_sampler.iteration),
            "tau_max": float(np.max(tau)),
            "tempering": float(tempering),
        }
        logger.info('tau: %s', tau_all_params)
        logger.info(f"MCMC sampling took {time_sampling_s:.1f} seconds")
        
        # Process MCMC results (chain file I/O — not counted in sampling time)
        self._process_mcmc_results(emcee_sampler, tempering)
        return time_sampling_s

    def _run_nautilus_sampling(self, tempering: float) -> float:
        """Run nautilus sampling for final iteration.

        Returns:
            Wall-clock seconds spent in nautilus.run only (excludes chain I/O).
        """
        from nautilus import Sampler

        if self.emu_pipeline is None:
            logger.warning("emu_pipeline is None, setting it up now (this should happen in execute())")
            self.compute_fiducial_setup_emu_pipeline()
        
        # # Set up resume filepath if available
        try:
            resume_filepath = self.output.name_for_sampler_resume_info()
            if resume_filepath is not None:
                resume_filepath = resume_filepath + "_nautilus.hdf5"
            else:
                resume_filepath = None
        except NotImplementedError:
            resume_filepath = None
        
        logger.info(f"Starting Nautilus sampling with n_live={self.nautilus_n_live}")
        
        # Capture current model directory so workers (which never run execute()) load the same
        # per-likelihood emulators when the pool pickles these callables. Using the
        # shared helper keeps this in sync with the emcee path and with
        # utils._ensure_emulator, so workers reload after e.g. a final-step KL
        # retrain instead of serving a stale cached emulator.
        current_model_path = self._worker_emu_model_path()
        # When using a pool, workers load from disk; ensure every per-likelihood
        # emulator is on disk even if save_output is not "all". (Only relevant
        # for from-scratch runs; a pre-trained run has current_model_path=None
        # and workers load from load_emu_filename.)
        if current_model_path is not None and self.pool is not None and self.emulator:
            emulators_dict = (
                self.emulator if isinstance(self.emulator, dict)
                else {self.likelihood_names[0]: self.emulator}
            )
            os.makedirs(current_model_path, exist_ok=True)
            for name, emu in emulators_dict.items():
                info_file = os.path.join(current_model_path, name) + ".npz"
                if not os.path.exists(info_file):
                    logger.info(
                        f"Saving emulator for '{name}' to disk so workers can load it"
                    )
                    emu.save_to(os.path.join(current_model_path, name))
        # Module-level callables + partial(model_path=...) pickle for MPI; nested defs do not.
        prior_transform_with_path = partial(
            prior_transform, model_path=current_model_path
        )
        log_prob_nautilus_with_path = partial(
            log_probability_function_nautilus, model_path=current_model_path
        )

        # Create nautilus sampler
        nautilus_sampler = Sampler(
            prior_transform_with_path,
            log_prob_nautilus_with_path,
            self.ndim,
            n_live=self.nautilus_n_live,
            n_update=self.nautilus_n_update,
            enlarge_per_dim=self.nautilus_enlarge_per_dim,
            n_points_min=self.nautilus_n_points_min,
            split_threshold=self.nautilus_split_threshold,
            n_networks=self.nautilus_n_networks,
            n_batch=self.nautilus_n_batch,
            seed=self.seed,
            filepath=resume_filepath,
            # Never resume: a status file left by an earlier run belongs to
            # a different emulator.
            resume=False,
            pool=self.pool,
            blobs_dtype=float
        )
        
        # Run nautilus
        start_time = default_timer()
        nautilus_sampler.run(
            f_live=self.nautilus_f_live,
            n_shell=self.nautilus_n_shell,
            n_eff=self.nautilus_n_eff,
            n_like_max=self.nautilus_n_like_max,
            discard_exploration=self.nautilus_discard_exploration,
            verbose=True
        )
        end_time = default_timer()
        time_sampling_s = end_time - start_time
        
        logger.info(f"Nautilus sampling took {time_sampling_s:.1f} seconds")
        
        # Process nautilus results (chain file I/O — not counted in sampling time)
        self._process_nautilus_results(nautilus_sampler, tempering)
        return time_sampling_s

    def _build_nuts_likelihood_contexts(self, data_vectors, data_inv_covariance):
        """Pair each trained emulator with its data vector and inverse covariance.

        One context per CosmoSIS likelihood. With ``spectrum_emulators=T`` the
        likelihood's emulator is a ``CompositeSpectrumEmulator``: the probe
        networks fill disjoint slices of one theory vector, and chi2 uses the
        *full* inverse covariance (including cross-probe blocks). Per-spectrum
        likelihoods are never formed or summed.
        """
        if isinstance(self.emulator, dict):
            emulators = self.emulator
        else:
            name = (
                self.likelihood_names[0]
                if getattr(self, "likelihood_names", None)
                else "likelihood"
            )
            emulators = {name: self.emulator}

        contexts = []
        for name, emu in emulators.items():
            if name not in data_vectors or name not in data_inv_covariance:
                logger.warning(
                    f"NUTS: skipping likelihood '{name}' — missing data vector "
                    "or inverse covariance"
                )
                continue
            if not hasattr(emu, "predict_vector"):
                raise TypeError(
                    f"Unsupported emulator type for NUTS: {type(emu).__name__} ('{name}')"
                )
            contexts.append({
                "name": name,
                "emulator": emu,
                "data_vector": np.atleast_1d(np.asarray(data_vectors[name], dtype=np.float64)),
                "inv_covariance": np.atleast_2d(
                    np.asarray(data_inv_covariance[name], dtype=np.float64)
                ),
            })
            logger.info(
                f"NUTS: emulated likelihood '{name}' ({type(emu).__name__}, "
                f"{contexts[-1]['data_vector'].size} modes)"
            )

        if not contexts:
            raise RuntimeError(
                "NUTS needs at least one emulated likelihood with a data vector "
                "and inverse covariance; none were found"
            )
        if len(contexts) > 1:
            logger.info(
                f"NUTS will sum chi2 over {len(contexts)} likelihoods: "
                f"{[c['name'] for c in contexts]}"
            )
        return contexts

    def _nuts_log_prior(self, physical, jnp):
        """Differentiable log prior over the varied parameters."""
        from ....runtime.prior import GaussianPrior, TruncatedGaussianPrior, UniformPrior

        log_prior = 0.0
        for i, param in enumerate(self.pipeline.varied_params):
            value = physical[i]
            prior = param.prior
            in_bounds = (value >= param.limits[0]) & (value <= param.limits[1])
            if isinstance(prior, UniformPrior):
                term = prior.norm
            elif isinstance(prior, (GaussianPrior, TruncatedGaussianPrior)):
                term = -0.5 * (value - prior.mu) ** 2 / prior.sigma2 - prior.norm
            else:
                raise NotImplementedError(
                    f"NUTS supports uniform and (truncated) Gaussian priors, "
                    f"not {type(prior).__name__} on {param}"
                )
            log_prior = log_prior + jnp.where(in_bounds, term, -jnp.inf)
        return log_prior

    def _nuts_log_posterior(self, physical, contexts, tempering, jnp):
        """Tempered log posterior from the emulators, differentiable in JAX.

        Independent chi2 terms are only summed across separate CosmoSIS
        likelihoods, never across the spectra of one likelihood.
        """
        varied_names = [str(p) for p in self.pipeline.varied_params]
        log_like = 0.0
        for context in contexts:
            theory = context["emulator"].predict_vector(physical, varied_names, jnp)
            diff = theory - context["data_vector"]
            log_like = log_like - 0.5 * diff @ context["inv_covariance"] @ diff
        return (log_like + self._nuts_log_prior(physical, jnp)) * tempering

    def _nuts_log_density(self, coords, contexts, tempering, jnp):
        """Log density in the coordinates NUTS samples.

        In physical space this is the tempered posterior. In the unit cube
        (where u is the prior CDF of each parameter) the prior is already in
        the transform, since dx/du = 1/p(x); so the unit-cube density of the
        tempered target (L p)^T is (L p)^T / p.
        """
        if not self.nuts_sample_unit_space:
            return self._nuts_log_posterior(coords, contexts, tempering, jnp)
        physical = self._unit_to_physical(coords, jnp)
        log_post = self._nuts_log_posterior(physical, contexts, tempering, jnp)
        return log_post - self._nuts_log_prior(physical, jnp)

    def _verify_nuts_gradients(self, test_coords: np.ndarray, contexts, tempering: float) -> None:
        """Compare autodiff gradients of the NUTS target with finite differences."""
        import jax
        import jax.numpy as jnp

        def log_density(coords):
            return self._nuts_log_density(coords, contexts, tempering, jnp)

        test_coords = np.asarray(test_coords, dtype=np.float64)
        value, grad = jax.value_and_grad(log_density)(jnp.asarray(test_coords))
        grad = np.asarray(grad)

        eps = 1e-6
        grad_fd = np.zeros_like(test_coords)
        for i in range(test_coords.size):
            step = np.zeros_like(test_coords)
            step[i] = eps
            grad_fd[i] = (float(log_density(test_coords + step))
                          - float(log_density(test_coords - step))) / (2 * eps)

        # The emulator log posterior should match the emulated pipeline's
        if self.nuts_sample_unit_space:
            physical = np.asarray(self._unit_to_physical(test_coords, np), dtype=float)
        else:
            physical = test_coords
        pipeline_post = self.emu_pipeline.run_results(physical).post * tempering
        jax_post = float(self._nuts_log_posterior(jnp.asarray(physical), contexts,
                                                  tempering, jnp))

        logger.info("=" * 60)
        logger.info("NUTS gradient check")
        logger.info(f"Log posterior (JAX emulator): {jax_post:.6f}")
        logger.info(f"Log posterior (emulated pipeline): {pipeline_post:.6f}")
        logger.info("Parameter | Autodiff gradient | Finite-difference gradient | Relative error")
        max_rel_error = 0.0
        for i, param in enumerate(self.pipeline.varied_params):
            scale = max(abs(grad[i]), abs(grad_fd[i]), 1e-10)
            rel_error = abs(grad[i] - grad_fd[i]) / scale
            max_rel_error = max(max_rel_error, rel_error)
            logger.info(f"{str(param):30s} | {grad[i]:15.6e} | {grad_fd[i]:15.6e} | {rel_error:10.2e}")
        logger.info(f"Maximum relative error: {max_rel_error:.2e}")
        if max_rel_error > 0.01:
            logger.warning(
                f"NUTS gradients disagree with finite differences "
                f"(max relative error {max_rel_error:.2e}); sampling may be poor"
            )
        if np.isfinite(pipeline_post) and abs(jax_post - pipeline_post) > 0.01 * max(1.0, abs(pipeline_post)):
            logger.warning(
                "The JAX emulator log posterior differs from the emulated "
                f"pipeline's ({jax_post:.4f} vs {pipeline_post:.4f})"
            )
        logger.info("=" * 60)

    def _nuts_pilot_samples_for_mass(self) -> Optional[np.ndarray]:
        """Return previous ROSE samples in the NUTS coordinate space, if available."""
        self._maybe_load_nuts_pilot_chain()
        if self.nuts_sample_unit_space:
            samples = getattr(self, "unit_chain", None)
        else:
            samples = getattr(self, "chain", None)
        if samples is None:
            return None
        arr = np.asarray(samples, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < max(20, arr.shape[1] + 5):
            return None
        return arr

    def _has_in_memory_tempered_chain(self, *, min_rows: Optional[int] = None) -> bool:
        """True if ``unit_chain`` + ``chain_logpost`` from a prior ROSE MCMC exist."""
        unit = getattr(self, "unit_chain", None)
        logpost = getattr(self, "chain_logpost", None)
        if unit is None or logpost is None:
            return False
        n = len(unit)
        if n == 0 or n != len(logpost):
            return False
        if min_rows is not None and n < int(min_rows):
            return False
        return True

    def _find_latest_tempered_chain_file(self) -> str:
        """Find the highest-iteration ``*_tempering_*_iteration_*.txt`` near the output.

        Used when ``trained_before=F`` so final NumPyro/NUTS can recover the last
        emcee tempered chain if it is not already in memory (or as a file fallback).
        """
        import glob
        import re

        candidates = []
        search_dirs = []
        out = getattr(self, "output", None)
        base = getattr(out, "filename_base", None) if out is not None else None
        if base:
            search_dirs.append(os.path.dirname(os.path.abspath(base)) or ".")
        save_dir = str(getattr(self, "save_dir", "") or "").strip()
        if save_dir:
            # Chains live next to rose_outputs/, not inside it.
            parent = os.path.dirname(os.path.abspath(save_dir))
            if parent:
                search_dirs.append(parent)
            search_dirs.append(os.path.abspath(save_dir))
        search_dirs.append(os.path.abspath("."))

        seen = set()
        pat = re.compile(
            r"tempering_([0-9eE.+-]+)_iteration_(\d+)", re.IGNORECASE
        )
        for d in search_dirs:
            if not d or d in seen or not os.path.isdir(d):
                continue
            seen.add(d)
            for path in glob.glob(os.path.join(d, "*tempering_*_iteration_*.txt")):
                m = pat.search(os.path.basename(path))
                if not m:
                    continue
                try:
                    temper = float(m.group(1))
                    iteration = int(m.group(2))
                except ValueError:
                    continue
                candidates.append((iteration, temper, path))

        if not candidates:
            return ""
        # Prefer highest ROSE iteration; tie-break on largest tempering.
        candidates.sort(key=lambda t: (t[0], t[1]))
        return candidates[-1][2]

    def _load_chain_file_for_nuts(self, path: str, *, source: str) -> bool:
        """Load a CosmoSIS text chain into ``chain`` / ``unit_chain`` / ``chain_logpost``."""
        try:
            with open(path) as f:
                header = None
                for line in f:
                    if line.startswith("#") and "--" in line and "prior" in line:
                        header = line[1:].strip().split()
                        break
            if not header:
                raise ValueError("no parameter header found")
            data = np.loadtxt(path)
            if data.ndim == 1:
                data = data.reshape(1, -1)
            cols = {name: i for i, name in enumerate(header)}
            varied = [str(p) for p in self.pipeline.varied_params]
            missing = [p for p in varied if p not in cols]
            if missing:
                raise ValueError(f"pilot chain missing columns: {missing[:5]}...")
            physical = np.column_stack([data[:, cols[p]] for p in varied])
            if "post" in cols:
                logpost = np.asarray(data[:, cols["post"]], dtype=float)
            elif "tempered_post" in cols:
                logpost = np.asarray(data[:, cols["tempered_post"]], dtype=float)
            else:
                raise ValueError("pilot chain needs a 'post' (or tempered_post) column")
            unit = np.array(
                [self.pipeline.normalize_vector_to_prior(p) for p in physical]
            )
            self.chain = physical
            self.unit_chain = unit
            self.chain_logpost = logpost
            # Unknown file tempering; keep any previous value or None.
            if not hasattr(self, "chain_tempering") or self.chain_tempering is None:
                self.chain_tempering = float("nan")
            logger.info(
                f"Loaded {source} ({len(physical)} samples) from {path} "
                f"for NUTS/NumPyro init / mass matrix"
            )
            return True
        except Exception as exc:
            logger.warning(f"Failed to load {source} '{path}': {exc}")
            return False

    def _maybe_load_nuts_pilot_chain(self) -> None:
        """Ensure a tempered pilot chain is available for NUTS/NumPyro init.

        Priority:
        1. In-memory ``unit_chain`` / ``chain_logpost`` from the previous ROSE
           emcee iteration (``trained_before=F`` path).
        2. An explicit ``nuts_pilot_chain`` file.
        3. If ``trained_before=F``, auto-discover the latest
           ``*_tempering_*_iteration_*.txt`` next to the CosmoSIS output.
        """
        if getattr(self, "_nuts_pilot_chain_loaded", False):
            return

        if self._has_in_memory_tempered_chain():
            t = getattr(self, "chain_tempering", None)
            t_str = f"{float(t):.4g}" if t is not None and np.isfinite(float(t)) else "?"
            logger.info(
                f"NUTS/NumPyro pilot: using in-memory ROSE chain "
                f"(n={len(self.unit_chain)}, tempering={t_str})"
            )
            self._nuts_pilot_chain_loaded = True
            return

        path = str(getattr(self, "nuts_pilot_chain", "") or "").strip()
        source = "nuts_pilot_chain"
        if path and not os.path.exists(path):
            logger.warning(
                f"{source} not found: {path} "
                "(check spelling; will try latest tempered chain if available)"
            )
            path = ""

        if not path and not getattr(self, "trained_before", False):
            path = self._find_latest_tempered_chain_file()
            source = "latest tempered ROSE chain"
            if path:
                logger.info(
                    f"trained_before=F: auto-selected pilot chain for NumPyro/NUTS: {path}"
                )

        if not path:
            self._nuts_pilot_chain_loaded = True
            return

        ok = self._load_chain_file_for_nuts(path, source=source)
        self._nuts_pilot_chain_loaded = True
        if not ok and not getattr(self, "trained_before", False):
            # Last resort: another tempered file if the explicit path failed.
            alt = self._find_latest_tempered_chain_file()
            if alt and os.path.abspath(alt) != os.path.abspath(path):
                self._load_chain_file_for_nuts(
                    alt, source="latest tempered ROSE chain"
                )

    def _nuts_prior_widths(self) -> np.ndarray:
        """Physical prior widths ``high - low`` for each varied parameter."""
        return np.asarray(
            [float(p.limits[1] - p.limits[0]) for p in self.pipeline.varied_params],
            dtype=np.float64,
        )

    @staticmethod
    def _clip_unit_cube(unit: np.ndarray, eps: float = 1e-7) -> np.ndarray:
        """Clamp CosmoSIS unit-cube coordinates into the open interval ``(eps, 1-eps)``.

        NUTS / NumPyro treat the state as unconstrained reals, so leapfrog steps
        routinely produce values like ``-1e-7`` or ``1+1e-7``. CosmoSIS
        ``denormalize_from_prior`` requires ``[0, 1]`` strictly.
        """
        return np.clip(np.asarray(unit, dtype=np.float64), eps, 1.0 - eps)

    def _denormalize_unit_vector(self, unit: np.ndarray) -> np.ndarray:
        """``denormalize_vector_from_prior`` after clipping to the unit cube."""
        return self.pipeline.denormalize_vector_from_prior(self._clip_unit_cube(unit))

    @staticmethod
    def _logit_unit_cube(unit: np.ndarray, eps: float = 1e-7) -> np.ndarray:
        """Map unit-cube coords to unconstrained reals (inverse sigmoid)."""
        u = np.clip(np.asarray(unit, dtype=np.float64), eps, 1.0 - eps)
        return np.log(u) - np.log1p(-u)

    def _unit_to_physical(self, unit, xp):
        """Map CosmoSIS unit-cube coordinates to physical values by inverse prior CDF.

        Matches ``pipeline.denormalize_vector_from_prior``. (A linear map
        between the limits would be wrong for Gaussian priors on nuisance
        parameters.) Differentiable with ``xp=jax.numpy``.
        """
        from ....runtime.prior import GaussianPrior, TruncatedGaussianPrior, UniformPrior
        if xp is np:
            from scipy.special import ndtr, ndtri
        else:
            from jax.scipy.special import ndtr, ndtri

        # Stay inside (0, 1) for the edges of uniform priors and for ndtri
        unit = xp.clip(unit, 1e-7, 1.0 - 1e-7)
        pieces = []
        for i, param in enumerate(self.pipeline.varied_params):
            u = unit[i]
            prior = param.prior
            if isinstance(prior, UniformPrior):
                pieces.append(prior.a + u * (prior.b - prior.a))
            elif isinstance(prior, TruncatedGaussianPrior):
                cdf_a, cdf_b = ndtr(prior.a), ndtr(prior.b)
                pieces.append(prior.mu + prior.sigma * ndtri(cdf_a + u * (cdf_b - cdf_a)))
            elif isinstance(prior, GaussianPrior):
                pieces.append(prior.mu + prior.sigma * ndtri(u))
            else:
                raise NotImplementedError(
                    "NUTS with nuts_sample_unit_space=T supports uniform and "
                    f"(truncated) Gaussian priors, not {type(prior).__name__} on {param}"
                )
        return xp.stack(pieces)

    def _nuts_initial_inverse_mass(self, unconstrained: bool) -> Optional[np.ndarray]:
        """Starting inverse mass matrix from the previous ROSE chain, if any.

        It is the chain's variance (diagonal) or covariance (dense) in the
        coordinates NUTS samples; NumPyro keeps adapting it during warm-up.
        """
        if self.nuts_mass_matrix == "none":
            return None
        pilot = self._nuts_pilot_samples_for_mass()
        if pilot is None:
            return None
        if unconstrained:
            pilot = self._logit_unit_cube(pilot)
        max_rows = 5000
        if pilot.shape[0] > max_rows:
            rng = np.random.default_rng(getattr(self, "seed", None) or 0)
            pilot = pilot[rng.choice(pilot.shape[0], size=max_rows, replace=False)]
        if self.nuts_mass_matrix == "dense":
            cov = np.atleast_2d(np.cov(pilot, rowvar=False))
            logger.info("NUTS: initial dense mass matrix from the previous chain")
            # Keep it positive definite
            return cov + 1e-10 * np.eye(cov.shape[0])
        logger.info("NUTS: initial diagonal mass matrix from the previous chain")
        return np.maximum(np.var(pilot, axis=0), 1e-12)

    def _nuts_initial_states(self, n_chains: int) -> List[np.ndarray]:
        """Initial NUTS states in the sampling coordinate (unit or physical).

        Prefer the highest-posterior points from the previous tempered ROSE
        chain when available — starting from a random / last-training point is
        a common way for HMC to stick in a terrible basin. Falls back to
        pipeline starts with small jitter.
        """
        self._maybe_load_nuts_pilot_chain()
        ndim = len(self.pipeline.varied_params)
        logpost = getattr(self, "chain_logpost", None)
        if self.nuts_sample_unit_space:
            pool = getattr(self, "unit_chain", None)
        else:
            pool = getattr(self, "chain", None)

        starts = []
        if (
            pool is not None
            and logpost is not None
            and len(pool) == len(logpost)
            and len(pool) > 0
        ):
            order = np.argsort(np.asarray(logpost, dtype=float))[::-1]
            rng = np.random.default_rng(getattr(self, "seed", None) or 0)
            for i in range(n_chains):
                base = np.asarray(pool[order[i % len(order)]], dtype=np.float64)
                # Tiny jitter so multi-chain starts are not identical.
                if self.nuts_sample_unit_space:
                    jitter = 1e-3 * rng.normal(size=ndim)
                    starts.append(np.clip(base + jitter, 1e-6, 1.0 - 1e-6))
                else:
                    widths = self._nuts_prior_widths()
                    jitter = 1e-3 * widths * rng.normal(size=ndim)
                    starts.append(base + jitter)
            t = getattr(self, "chain_tempering", None)
            t_str = (
                f"{float(t):.4g}"
                if t is not None and np.isfinite(float(t))
                else "?"
            )
            logger.info(
                f"NUTS/NumPyro init: {n_chains} start(s) from top points of "
                f"latest tempered chain (tempering={t_str}, n={len(pool)}, "
                f"max logpost={float(logpost[order[0]]):.3g})"
            )
        else:
            if self.trained_before:
                logger.warning(
                    "NUTS/NumPyro init: no tempered chain available "
                    "(trained_before without a previous ROSE chain / "
                    "nuts_pilot_chain); using randomized / pipeline starts"
                )
            else:
                logger.warning(
                    "NUTS/NumPyro init: no in-memory or saved tempered chain "
                    "from the previous ROSE iteration; using training/pipeline "
                    "starts. For trained_before=F this usually means the last "
                    "emcee chain was empty or not stored."
                )
            for i in range(n_chains):
                # CosmoSIS randomized_start() returns *physical* prior draws
                # (Parameter.random_point), not unit-cube values.
                if self.trained_before:
                    physical = np.asarray(
                        self.pipeline.randomized_start(), dtype=np.float64
                    )
                    if self.nuts_sample_unit_space:
                        starts.append(
                            np.asarray(
                                self.pipeline.normalize_vector_to_prior(physical),
                                dtype=np.float64,
                            )
                        )
                    else:
                        starts.append(physical)
                    continue
                if len(getattr(self, "unit_sample", [])) > 0:
                    unit = np.asarray(self.unit_sample[-(i + 1)], dtype=np.float64)
                else:
                    unit = np.asarray(
                        self.pipeline.normalize_vector_to_prior(
                            np.array(
                                [p.start for p in self.pipeline.varied_params],
                                dtype=float,
                            )
                        ),
                        dtype=np.float64,
                    )
                if self.nuts_sample_unit_space:
                    starts.append(unit)
                else:
                    starts.append(
                        np.asarray(
                            self._denormalize_unit_vector(unit),
                            dtype=np.float64,
                        )
                    )
            logger.info(
                f"NUTS init: {n_chains} start(s) from training/pipeline "
                f"(no usable tempered posterior ranking)"
            )

        return [np.asarray(s, dtype=np.float64) for s in starts]

    def _run_nuts_sampling(self, tempering: float) -> float:
        """Run NumPyro's NUTS on the JAX emulator posterior.

        Used for ``final_sampler = nuts`` (or its older name ``numpyro``).
        The chains run on this process, in float64; with an MPI pool the
        other processes wait.

        Returns:
            Wall-clock seconds spent sampling (excludes chain file I/O).
        """
        utils_module.import_jax()
        import jax

        if self.emu_pipeline is None:
            self.compute_fiducial_setup_emu_pipeline()
        if not self.emulator:
            raise RuntimeError(
                "Emulators not set. Train or load them before NUTS sampling."
            )
        # Switched on globally rather than with the jax.enable_x64 context
        # manager, which only covers this thread and not NumPyro's
        # progress-bar callbacks.
        x64_before = bool(jax.config.jax_enable_x64)
        jax.config.update("jax_enable_x64", True)
        try:
            return self._run_nuts_sampling_x64(tempering)
        finally:
            jax.config.update("jax_enable_x64", x64_before)

    def _run_nuts_sampling_x64(self, tempering: float) -> float:
        import jax
        import jax.numpy as jnp
        from numpyro.diagnostics import summary as numpyro_summary
        from numpyro.infer import MCMC, NUTS

        n_chains = int(self.nuts_num_chains)
        chain_starts = self._nuts_initial_states(n_chains)
        if self.nuts_sample_unit_space:
            initial_physical = self._denormalize_unit_vector(chain_starts[0])
        else:
            initial_physical = np.asarray(chain_starts[0], dtype=float)
        logger.info(f"NUTS initial physical state: {initial_physical}")

        try:
            (
                _like,
                _theory,
                data_vectors,
                data_inv_covariance,
                _err,
                _block,
            ) = utils_module.task(initial_physical, self, True)
        except Exception as e:
            raise RuntimeError(
                "NUTS needs the data vectors and inverse covariances from the "
                f"pipeline, but extracting them failed: {e}"
            ) from e

        contexts = self._build_nuts_likelihood_contexts(data_vectors, data_inv_covariance)
        self._verify_nuts_gradients(chain_starts[0], contexts, tempering)

        # NumPyro samples unconstrained reals. In the unit cube we sample
        # z = logit(u), so leapfrog steps cannot leave (0, 1), and add the
        # sigmoid Jacobian so the target is unchanged.
        unconstrained = bool(self.nuts_sample_unit_space)
        if unconstrained:
            def potential_fn(z):
                u = jax.nn.sigmoid(z)
                log_jac = jnp.sum(jnp.log(u) + jnp.log1p(-u))
                return -self._nuts_log_density(u, contexts, tempering, jnp) - log_jac
            init_params = np.stack([self._logit_unit_cube(s) for s in chain_starts])
        else:
            def potential_fn(z):
                return -self._nuts_log_density(z, contexts, tempering, jnp)
            init_params = np.stack(chain_starts)

        kernel = NUTS(
            potential_fn=potential_fn,
            step_size=float(self.nuts_step_size),
            adapt_step_size=not self.nuts_use_fixed_step_size,
            inverse_mass_matrix=self._nuts_initial_inverse_mass(unconstrained),
            adapt_mass_matrix=self.nuts_mass_matrix != "none",
            dense_mass=self.nuts_mass_matrix == "dense",
            target_accept_prob=float(self.nuts_target_accept_prob),
            max_tree_depth=int(self.nuts_max_tree_depth),
        )
        mcmc = MCMC(
            kernel,
            num_warmup=int(self.nuts_num_warmup),
            num_samples=int(self.nuts_num_samples),
            num_chains=n_chains,
            progress_bar=bool(self.nuts_progress_bar),
            chain_method=str(self.nuts_chain_method),
        )

        logger.info(
            f"Starting NUTS: chains={n_chains}, warmup={self.nuts_num_warmup}, "
            f"samples={self.nuts_num_samples}, chain_method={self.nuts_chain_method}"
        )
        seed = int(self.seed) if self.seed is not None else 0
        start_time = default_timer()
        mcmc.run(
            jax.random.PRNGKey(seed),
            init_params=jnp.asarray(init_params if n_chains > 1 else init_params[0]),
            extra_fields=("diverging",),
        )
        time_sampling_s = default_timer() - start_time

        by_chain = np.asarray(mcmc.get_samples(group_by_chain=True), dtype=np.float64)
        n_divergent = int(np.sum(mcmc.get_extra_fields()["diverging"]))
        self.nuts_diagnostics = self._nuts_diagnostics(
            numpyro_summary(by_chain), n_divergent, by_chain.shape[0] * by_chain.shape[1]
        )

        samples = by_chain.reshape(-1, by_chain.shape[-1])
        if unconstrained:
            unit = 1.0 / (1.0 + np.exp(-samples))
            samples_physical = np.array([self._denormalize_unit_vector(u) for u in unit])
        else:
            samples_physical = samples

        chain_log_probs = []
        chain_blobs = []
        for sample in samples_physical:
            try:
                r = self.emu_pipeline.run_results(sample)
                chain_log_probs.append(r.post * tempering)
                chain_blobs.append((r.prior, r.extra))
            except Exception:
                chain_log_probs.append(-np.inf)
                chain_blobs.append((-np.inf, [np.nan] * self.pipeline.number_extra))

        self.chain = np.asarray(samples_physical, dtype=np.float64)
        self.nuts_logp = np.asarray(chain_log_probs, dtype=float)
        self.blobs = chain_blobs
        self.unit_chain = np.array(
            [self.pipeline.normalize_vector_to_prior(p) for p in self.chain]
        )

        logger.info(
            f"NUTS sampling took {time_sampling_s:.1f} seconds "
            f"({len(self.chain)} samples from {n_chains} chain(s))"
        )
        self._process_nuts_results(tempering)
        return time_sampling_s

    def _nuts_diagnostics(self, stats: Dict[str, Any], n_divergent: int,
                          n_samples: int) -> Dict[str, Any]:
        """Log and return R-hat, effective sample size and divergences."""
        stats = stats["Param:0"] if "Param:0" in stats else next(iter(stats.values()))
        r_hat = np.atleast_1d(np.asarray(stats["r_hat"], dtype=float))
        n_eff = np.atleast_1d(np.asarray(stats["n_eff"], dtype=float))
        logger.info("NUTS diagnostics (coordinates as sampled):")
        for i, param in enumerate(self.pipeline.varied_params):
            logger.info(f"  {str(param):30s} r_hat={r_hat[i]:.3f}  n_eff={n_eff[i]:.0f}")
        logger.info(f"  divergent transitions: {n_divergent} of {n_samples}")
        return {
            "max_r_hat": float(np.nanmax(r_hat)),
            "min_n_eff": float(np.nanmin(n_eff)),
            "n_divergent": n_divergent,
            "n_samples": n_samples,
        }

    def _process_nuts_results(self, tempering: float) -> None:
        """Process NUTS results and update output chains."""
        logp = self.nuts_logp
        self.blobs = self.blobs

        # Store the (untempered) posterior per chain point for credible-region
        # test-point selection in the next iteration.
        self.chain_logpost = np.asarray(logp) / tempering
        # NUTS samples are equal-weight (log-weight 0).
        self.chain_log_weights = np.zeros(len(self.chain))
        self.chain_tempering = float(tempering)

        self._begin_chain_output_file()
        for params, tempered_post, blob in zip(self.chain, logp, self.blobs):
            prior, extra = blob
            post = tempered_post / tempering
            self.output.parameters(params, extra, prior, tempered_post, post)
        self._finalize_chain_output_file(tempering, logp, nautilus_weights=False)
        logger.info(f"Generated {len(self.chain)} NUTS samples")

    def _copy_chain_file(self, suffix: str) -> None:
        """Copy the chain written so far to ``<output base><suffix><ext>``.

        Output formats without a file on disk (e.g. in-memory) are skipped.
        """
        out = self.output
        base = getattr(out, "filename_base", None)
        if base is not None:
            out.flush()
            main_file = base + out.FILE_EXTENSION
            # The text output writes nothing until the first sample arrives
            if os.path.exists(main_file) and os.path.getsize(main_file) > 0:
                shutil.copyfile(main_file, base + suffix + out.FILE_EXTENSION)

    def _archive_and_reset_chain_file(self, suffix: str) -> None:
        """Copy the chain written so far to ``<output base><suffix><ext>``,
        then rewind the main output file so the next chain replaces it.
        """
        self._copy_chain_file(suffix)
        self.output.reset_to_chain_start()

    def copy_finished_tempered_chain(self) -> None:
        """Save the tempered chain of the round just finished under its
        archive name.

        Normally that happens when the next chain starts. Doing it at the end
        of the round as well means a resumed run, which starts a new main
        output file, does not lose it.
        """
        if self.save_output == SAVE_ALL and 0 < self.iterations < self.max_iterations:
            self._copy_chain_file(
                f"_tempering_{self.tempering[self.iterations - 1]}"
                f"_iteration_{self.iterations}"
            )

    def _begin_chain_output_file(self) -> None:
        """Archive/reset the CosmoSIS output file before writing a new chain.

        Convergence-loop untempered chains set ``_chain_save_suffix`` (e.g.
        ``_from_emumodel_4``). Those must not reuse the tempered
        ``_tempering_*_iteration_*`` path, which would overwrite the last
        tempered chain. Any tempered chain still sitting in the main file is
        archived once first.
        """
        suffix = getattr(self, "_chain_save_suffix", None)
        if suffix:
            if (
                self.save_output == SAVE_ALL
                and 0 < self.iterations < self.max_iterations
                and not getattr(self, "_tempered_chain_archived", False)
            ):
                tsuffix = (
                    f"_tempering_{self.tempering[self.iterations - 1]}"
                    f"_iteration_{self.iterations}"
                )
                self._archive_and_reset_chain_file(tsuffix)
                self._tempered_chain_archived = True
            else:
                self.output.reset_to_chain_start()
            return

        if self.save_output == SAVE_ALL and 0 < self.iterations < self.max_iterations:
            tsuffix = (
                f"_tempering_{self.tempering[self.iterations - 1]}"
                f"_iteration_{self.iterations}"
            )
            self._archive_and_reset_chain_file(tsuffix)
            self._tempered_chain_archived = True
        else:
            self.output.reset_to_chain_start()

    def _finalize_chain_output_file(
        self,
        tempering: float,
        logp: np.ndarray,
        nautilus_weights: bool = False,
        log_weights: Optional[np.ndarray] = None,
    ) -> None:
        """After writing samples, archive convergence chains as ``_from_emumodel_*``."""
        suffix = getattr(self, "_chain_save_suffix", None)
        if not suffix:
            return
        # Rename the just-written main file to ..._from_emumodel_N.txt
        self._archive_and_reset_chain_file(suffix)
        logger.info("Saved chain to output file with suffix %s", suffix)
        # Keep the same samples in the main chain file as the latest posterior.
        self.output.reset_to_chain_start()
        blobs = getattr(self, "blobs", None)
        if blobs is None:
            return
        for i, (params, tempered_post, blob) in enumerate(
            zip(self.chain, logp, blobs)
        ):
            prior, extra = blob
            post = tempered_post / tempering
            if nautilus_weights:
                w = 0.0 if log_weights is None else float(log_weights[i])
                self.output.parameters(params, extra, prior, tempered_post, post, w)
            else:
                self.output.parameters(params, extra, prior, tempered_post, post)

    def _process_mcmc_results(self, emcee_sampler: Any, tempering: float) -> None:
        """Process MCMC results and update output chains."""
        # Base the burn-in on the *actual* number of iterations run, not the
        # configured maximum. Otherwise an early-converged chain (e.g. emcee
        # stopping at 1500 / 5000 steps) would have every sample discarded
        # when using a fractional burn-in, leaving `self.chain` empty and
        # breaking downstream resampling.
        n_iterations = emcee_sampler.get_chain().shape[0]
        if self.emcee_burn < 1:
            burn = int(self.emcee_burn * n_iterations)
        else:
            burn = int(self.emcee_burn)
        # Always keep at least one walker-step so the chain isn't empty.
        burn = min(burn, max(0, n_iterations - 1))

        # Extract chains
        self.unit_chain = emcee_sampler.get_chain(discard=burn, thin=self.emcee_thin, flat=True)
        logp = emcee_sampler.get_log_prob(discard=burn, thin=self.emcee_thin, flat=True)
        self.blobs = emcee_sampler.get_blobs(discard=burn, thin=self.emcee_thin, flat=True)
        if len(self.unit_chain) == 0:
            raise RuntimeError(
                f"emcee produced an empty chain after burn-in "
                f"(iterations={n_iterations}, burn={burn}, thin={self.emcee_thin}). "
                "Reduce emcee_burn or increase emcee_samples."
            )
        
        # Transform to physical parameters
        self.chain = np.array([
            self.pipeline.denormalize_vector_from_prior(p) for p in self.unit_chain
        ])

        # Store the (untempered) posterior per chain point, aligned with
        # self.chain/self.unit_chain, so the next iteration can select test
        # points from the 1-sigma credible region of this chain.
        self.chain_logpost = np.asarray(logp) / tempering
        # emcee samples are equal-weight (log-weight 0); recorded so the
        # per-iteration KL diagnostic can treat all samplers uniformly.
        self.chain_log_weights = np.zeros(len(self.chain))
        self.chain_tempering = float(tempering)

        self._begin_chain_output_file()
        for params, tempered_post, extra in zip(self.chain, logp, self.blobs):
            prior, extra = extra
            post = tempered_post / tempering
            if self.final_sampler == "nautilus":
                self.output.parameters(params, extra, prior, tempered_post, post, 0.0)
            else:
                self.output.parameters(params, extra, prior, tempered_post, post)
        self._finalize_chain_output_file(tempering, logp, nautilus_weights=False)
        logger.info(f"Generated {len(self.chain)} chain samples")

    def _process_nautilus_results(self, nautilus_sampler: Any, tempering: float) -> None:
        """Process nautilus results and update output chains."""
        try:
            # Try to get posterior samples with blobs
            results = nautilus_sampler.posterior(return_blobs=True)
            has_blobs = True
        except ValueError as e:
            if "No blobs have been calculated" in str(e):
                logger.warning("Nautilus did not calculate blobs, computing them manually")
                # Get posterior samples without blobs
                results = nautilus_sampler.posterior(return_blobs=False)
                has_blobs = False
            else:
                raise e
        
        # Extract results
        samples = results[0]  # Physical parameter samples
        log_weights = results[1]  # Log weights
        log_likelihoods = results[2]  # Log likelihoods
        
        if has_blobs and len(results) > 3:
            blobs = results[3]  # Blobs (prior, extra)
            # Handle blobs - nautilus returns flattened format
            if isinstance(blobs[0], (int, float)):
                # Single scalar per sample (just prior)
                priors = blobs
                extras = [None] * len(blobs)
            else:
                # Tuple of scalars per sample (prior + extra data)
                priors = np.array([r[0] for r in blobs])
                extras = []
                for r in blobs:
                    if len(r) > 1:
                        # Convert extra data to list
                        extra_data = list(r[1:]) if len(r) > 1 else None
                        extras.append(extra_data)
                    else:
                        extras.append(None)
        else:
            # Compute priors manually
            logger.info("Computing priors manually for nautilus samples")
            priors = []
            extras = []
            for sample in samples:
                # Convert to unit cube for prior calculation
                unit_sample = self.pipeline.normalize_vector_to_prior(sample)
                prior = self.pipeline.prior(unit_sample)
                priors.append(prior)
                extras.append(None)  # No extra data for nautilus
        
        # Calculate posterior probabilities
        posts = log_likelihoods + priors
        
        # Store results in the same format as emcee for compatibility
        self.chain = samples
        self.unit_chain = np.array([
            self.pipeline.normalize_vector_to_prior(p) for p in samples
        ])

        # Store the (untempered) posterior per chain point for credible-region
        # test-point selection in the next iteration.
        self.chain_logpost = np.asarray(posts)
        # Nautilus returns IMPORTANCE-WEIGHTED samples: the raw sample cloud
        # includes a broad low-weight exploration tail. Storing the log-weights
        # lets the per-iteration KL diagnostic weight the samples correctly
        # (otherwise the unweighted covariance is hugely inflated and the
        # Gaussian KL blows up).
        self.chain_log_weights = np.asarray(log_weights, dtype=float)
        self.chain_tempering = float(tempering)
        
        # Create log probability array (tempered)
        tempered_posts = posts * tempering
        logp = tempered_posts
        
        # Store blobs in emcee-compatible format
        self.blobs = list(zip(priors, extras))

        self._begin_chain_output_file()
        for params, tempered_post, blob, log_weight in zip(
            self.chain, logp, self.blobs, log_weights
        ):
            prior, extra = blob
            post = tempered_post / tempering
            if extra is None:
                extra = []
            self.output.parameters(params, extra, prior, tempered_post, post, log_weight)
        self._finalize_chain_output_file(
            tempering, logp, nautilus_weights=True, log_weights=log_weights
        )
        logger.info(f"Generated {len(self.chain)} nautilus samples with weights")

    def get_emcee_start(self) -> np.ndarray:
        """Get starting positions for MCMC walkers.
        
        Returns:
            Array of starting positions in unit hypercube
            
        TODO: Improve by selecting high-likelihood samples and adding noise
        """
        if len(self.unit_sample) < self.emcee_walkers:
            raise RuntimeError(f"Not enough training samples ({len(self.unit_sample)}) "
                             f"for {self.emcee_walkers} walkers")
        
        # For now, just take the last N samples
        # TODO: Select best samples and add small random perturbations
        return self.unit_sample[-self.emcee_walkers:]

