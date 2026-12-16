"""
Sampling the emulated posterior.

ROSE samples with emcee in every round, and with ``final_sampler`` (emcee,
nautilus or NUTS) in the last. Each sampler is a class with a ``run(context,
tempering)`` method returning a :class:`~.data.Chain`; writing the chain to
the output file is left to the caller.

emcee and nautilus can use a process pool. The functions they evaluate are
module-level ones in ``utils``, which find this process's ROSE sampler and
make sure it holds the same emulator as the master process (see
``utils.get_sampler``).
"""

import logging
import os
from dataclasses import dataclass
from functools import partial
from timeit import default_timer
from typing import Any, Optional

import numpy as np

from .data import Chain, PointSet
from .emulators import EmulatorSet
from .pipeline_setup import EmulatedPipeline
from .settings import EmceeSettings, EmulationSettings, NautilusSettings, RoseSettings
from .utils import log_probability_function, log_probability_function_nautilus, prior_transform

logger = logging.getLogger(__name__)


@dataclass
class SamplingContext:
    """What a sampler needs from the rest of ROSE."""
    # The full pipeline: priors, parameter transforms and data vectors
    pipeline: Any
    emulated: EmulatedPipeline
    emulators: EmulatorSet
    emulation: EmulationSettings
    pool: Any
    seed: Optional[int]
    output: Any
    save_dir: str
    # Starting points: the training set, and the previous round's chain
    training_set: Optional[PointSet]
    previous_chain: Optional[Chain]

    @property
    def ndim(self) -> int:
        return len(self.pipeline.varied_params)

    @property
    def trained_before(self) -> bool:
        return self.emulation.trained_before


def make_final_sampler(settings: RoseSettings, emcee_sampler: "EmceeSampler"):
    """The sampler for the final round."""
    if settings.final_sampler == "nuts":
        from .nuts import NutsSampler
        return NutsSampler(settings.nuts)
    if settings.final_sampler == "nautilus":
        return NautilusSampler(settings.nautilus)
    return emcee_sampler


class EmceeSampler:
    """emcee in the prior unit cube, stopping early once the autocorrelation
    time has settled."""
    name = "emcee"

    def __init__(self, settings: EmceeSettings):
        self.settings = settings

    def start_positions(self, ctx: SamplingContext) -> np.ndarray:
        """Walker starts in the unit cube: random prior draws for a
        pre-trained emulator, otherwise the latest training points."""
        walkers = self.settings.walkers
        if ctx.trained_before:
            return [
                ctx.pipeline.normalize_vector_to_prior(ctx.pipeline.randomized_start())
                for _ in range(walkers)
            ]
        unit = ctx.training_set.unit
        if len(unit) < walkers:
            raise RuntimeError(f"Not enough training samples ({len(unit)}) "
                               f"for {walkers} walkers")
        return unit[-walkers:]

    def run(self, ctx: SamplingContext, tempering: float) -> Chain:
        import emcee
        s = self.settings
        # The model path lets pool workers load the emulator this process
        # holds; see utils.get_sampler.
        model_path = ctx.emulators.worker_path()
        sampler = emcee.EnsembleSampler(
            s.walkers, ctx.ndim, log_probability_function,
            args=[tempering, model_path], pool=ctx.pool,
        )
        start_pos = self.start_positions(ctx)
        logger.info(f"Starting MCMC with {len(start_pos)} walkers")

        start_time = default_timer()
        old_tau = np.inf
        converged = False
        tau = np.full(ctx.ndim, np.nan)
        print("Running production...")
        for _ in sampler.sample(start_pos, iterations=s.samples, progress=True, store=True):
            # Check convergence every 100 steps
            if sampler.iteration % 100:
                continue
            tau = sampler.get_autocorr_time(tol=0)
            converged = np.all(tau * 50 < sampler.iteration)
            converged &= np.all(np.abs(old_tau - tau) / tau < 0.01)
            if converged:
                break
            old_tau = tau
        sampling_time = default_timer() - start_time
        logger.info(f'tau: {tau}')
        logger.info(f"MCMC sampling took {sampling_time:.1f} seconds")

        # Base the burn-in on the number of steps actually run, not the
        # maximum, so that an early-converged chain is not all discarded.
        n_steps = sampler.get_chain().shape[0]
        burn = int(s.burn * n_steps) if s.burn < 1 else int(s.burn)
        # Always keep at least one walker-step so the chain isn't empty.
        burn = min(burn, max(0, n_steps - 1))
        unit = sampler.get_chain(discard=burn, thin=s.thin, flat=True)
        logp = sampler.get_log_prob(discard=burn, thin=s.thin, flat=True)
        blobs = sampler.get_blobs(discard=burn, thin=s.thin, flat=True)
        if len(unit) == 0:
            raise RuntimeError(
                f"emcee produced an empty chain after burn-in "
                f"(iterations={n_steps}, burn={burn}, thin={s.thin}). "
                "Reduce emcee_burn or increase emcee_samples."
            )

        theta = np.array([ctx.pipeline.denormalize_vector_from_prior(p) for p in unit])
        return Chain(
            theta=theta,
            unit=unit,
            logpost=np.asarray(logp) / tempering,
            tempered_logpost=logp,
            tempering=float(tempering),
            log_weights=np.zeros(len(theta)),
            priors=[b[0] for b in blobs],
            extras=[b[1] for b in blobs],
            sampler=self.name,
            diagnostics={
                "converged": bool(converged),
                "n_steps": int(sampler.iteration),
                "tau_max": float(np.max(tau)),
                "tempering": float(tempering),
            },
            sampling_time=sampling_time,
        )


class NautilusSampler:
    """Nautilus nested sampling, for the final round only. Its samples are
    weighted."""
    name = "nautilus"

    def __init__(self, settings: NautilusSettings):
        self.settings = settings

    def run(self, ctx: SamplingContext, tempering: float) -> Chain:
        from nautilus import Sampler
        s = self.settings

        try:
            resume_filepath = ctx.output.name_for_sampler_resume_info()
            if resume_filepath is not None:
                resume_filepath = resume_filepath + "_nautilus.hdf5"
        except NotImplementedError:
            resume_filepath = None

        logger.info(f"Starting Nautilus sampling with n_live={s.n_live}")
        model_path = ctx.emulators.worker_path()
        # Workers load the emulators from disk, so make sure they are there.
        if model_path is not None and ctx.pool is not None and ctx.emulators.emulators:
            os.makedirs(model_path, exist_ok=True)
            for name, emu in ctx.emulators.emulators.items():
                if not os.path.exists(os.path.join(model_path, name) + ".npz"):
                    logger.info(f"Saving emulator for '{name}' to disk so workers can load it")
                    emu.save_to(os.path.join(model_path, name))

        # Module-level callables with partial(...) can be pickled for MPI
        sampler = Sampler(
            partial(prior_transform, model_path=model_path),
            partial(log_probability_function_nautilus, model_path=model_path),
            ctx.ndim,
            n_live=s.n_live,
            n_update=s.n_update,
            enlarge_per_dim=s.enlarge_per_dim,
            n_points_min=s.n_points_min,
            split_threshold=s.split_threshold,
            n_networks=s.n_networks,
            n_batch=s.n_batch,
            seed=ctx.seed,
            filepath=resume_filepath,
            # Never resume: a status file left by an earlier run belongs to
            # a different emulator.
            resume=False,
            pool=ctx.pool,
            blobs_dtype=float,
        )
        start_time = default_timer()
        sampler.run(
            f_live=s.f_live,
            n_shell=s.n_shell,
            n_eff=s.n_eff,
            n_like_max=s.n_like_max,
            discard_exploration=s.discard_exploration,
            verbose=True,
        )
        sampling_time = default_timer() - start_time
        logger.info(f"Nautilus sampling took {sampling_time:.1f} seconds")

        try:
            results = sampler.posterior(return_blobs=True)
            has_blobs = True
        except ValueError as e:
            if "No blobs have been calculated" not in str(e):
                raise
            logger.warning("Nautilus did not calculate blobs, computing them manually")
            results = sampler.posterior(return_blobs=False)
            has_blobs = False
        samples, log_weights, log_likelihoods = results[0], results[1], results[2]

        if has_blobs and len(results) > 3:
            blobs = results[3]
            if isinstance(blobs[0], (int, float)):
                # Single scalar per sample (just prior)
                priors = blobs
                extras = [[] for _ in blobs]
            else:
                # Prior followed by the extra (derived) parameters
                priors = np.array([r[0] for r in blobs])
                extras = [list(r[1:]) if len(r) > 1 else [] for r in blobs]
        else:
            logger.info("Computing priors manually for nautilus samples")
            priors = [ctx.pipeline.prior(ctx.pipeline.normalize_vector_to_prior(p))
                      for p in samples]
            extras = [[] for _ in samples]

        # Nautilus sampled the likelihood, with the prior in the transform
        posts = log_likelihoods + np.asarray(priors, dtype=float)
        return Chain(
            theta=samples,
            unit=np.array([ctx.pipeline.normalize_vector_to_prior(p) for p in samples]),
            logpost=np.asarray(posts),
            tempered_logpost=posts * tempering,
            tempering=float(tempering),
            # Nautilus samples are importance-weighted, with a broad
            # low-weight exploration tail
            log_weights=np.asarray(log_weights, dtype=float),
            priors=priors,
            extras=extras,
            sampler=self.name,
            sampling_time=sampling_time,
        )
