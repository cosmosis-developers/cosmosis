"""
NumPyro's NUTS on the emulated posterior, for ``final_sampler = nuts``.

NUTS needs gradients, so it does not run the emulated CosmoSIS pipeline:
it computes a Gaussian likelihood for each emulated likelihood directly
from the JAX version of its emulator, plus a differentiable prior. That
means it only supports whole-pipeline emulation of Gaussian likelihoods,
and uniform or (truncated) Gaussian priors.

The chains run on this process, in float64; with an MPI pool the other
processes wait.
"""

import logging
import glob
import os
import re
from timeit import default_timer
from typing import Any, Dict, List, Optional

import numpy as np

from ....runtime.prior import GaussianPrior, TruncatedGaussianPrior, UniformPrior
from .data import Chain
from .sampling import SamplingContext
from .settings import NutsSettings
from .utils import import_jax

logger = logging.getLogger(__name__)


def _clip_unit_cube(unit: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Clamp unit-cube coordinates into the open interval ``(eps, 1-eps)``.

    NUTS treats the state as unconstrained reals, so its steps can produce
    values like ``-1e-7`` or ``1+1e-7``, which CosmoSIS rejects.
    """
    return np.clip(np.asarray(unit, dtype=np.float64), eps, 1.0 - eps)


def _logit_unit_cube(unit: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Map unit-cube coords to unconstrained reals (inverse sigmoid)."""
    u = np.clip(np.asarray(unit, dtype=np.float64), eps, 1.0 - eps)
    return np.log(u) - np.log1p(-u)


class NutsSampler:
    name = "nuts"

    def __init__(self, settings: NutsSettings):
        self.settings = settings

    def run(self, ctx: SamplingContext, tempering: float) -> Chain:
        import_jax()
        import jax

        if not ctx.emulators.emulators:
            raise RuntimeError("Emulators not set. Train or load them before NUTS sampling.")
        # Switched on globally rather than with the jax.enable_x64 context
        # manager, which only covers this thread and not NumPyro's
        # progress-bar callbacks.
        x64_before = bool(jax.config.jax_enable_x64)
        jax.config.update("jax_enable_x64", True)
        try:
            return self._run_x64(ctx, tempering)
        finally:
            jax.config.update("jax_enable_x64", x64_before)

    def _run_x64(self, ctx: SamplingContext, tempering: float) -> Chain:
        import jax
        import jax.numpy as jnp
        from numpyro.diagnostics import summary as numpyro_summary
        from numpyro.infer import MCMC, NUTS

        s = self.settings
        pipeline = ctx.pipeline
        pilot = self._pilot_chain(ctx)
        n_chains = int(s.num_chains)
        chain_starts = self._initial_states(ctx, pilot, n_chains)
        # The data vectors and inverse covariances were read from the full
        # pipeline when the emulated pipeline was set up
        contexts = self._likelihood_contexts(
            ctx.emulators.emulators, ctx.emulated.data, ctx.emulated.inv_cov
        )
        self._verify_gradients(ctx, chain_starts[0], contexts, tempering)

        # NumPyro samples unconstrained reals. In the unit cube we sample
        # z = logit(u), so leapfrog steps cannot leave (0, 1), and add the
        # sigmoid Jacobian so the target is unchanged.
        unconstrained = bool(s.sample_unit_space)
        if unconstrained:
            def potential_fn(z):
                u = jax.nn.sigmoid(z)
                log_jac = jnp.sum(jnp.log(u) + jnp.log1p(-u))
                return -self._log_density(pipeline, u, contexts, tempering, jnp) - log_jac
            init_params = np.stack([_logit_unit_cube(x) for x in chain_starts])
        else:
            def potential_fn(z):
                return -self._log_density(pipeline, z, contexts, tempering, jnp)
            init_params = np.stack(chain_starts)

        kernel = NUTS(
            potential_fn=potential_fn,
            step_size=float(s.step_size),
            adapt_step_size=not s.use_fixed_step_size,
            inverse_mass_matrix=self._initial_inverse_mass(ctx, pilot, unconstrained),
            adapt_mass_matrix=s.mass_matrix != "none",
            dense_mass=s.mass_matrix == "dense",
            target_accept_prob=float(s.target_accept_prob),
            max_tree_depth=int(s.max_tree_depth),
        )
        mcmc = MCMC(
            kernel,
            num_warmup=int(s.num_warmup),
            num_samples=int(s.num_samples),
            num_chains=n_chains,
            progress_bar=bool(s.progress_bar),
            chain_method=str(s.chain_method),
        )
        logger.info(
            f"Starting NUTS: chains={n_chains}, warmup={s.num_warmup}, "
            f"samples={s.num_samples}, chain_method={s.chain_method}"
        )
        seed = int(ctx.seed) if ctx.seed is not None else 0
        start_time = default_timer()
        mcmc.run(
            jax.random.PRNGKey(seed),
            init_params=jnp.asarray(init_params if n_chains > 1 else init_params[0]),
            extra_fields=("diverging",),
        )
        sampling_time = default_timer() - start_time

        by_chain = np.asarray(mcmc.get_samples(group_by_chain=True), dtype=np.float64)
        n_divergent = int(np.sum(mcmc.get_extra_fields()["diverging"]))
        diagnostics = self._diagnostics(
            pipeline, numpyro_summary(by_chain), n_divergent,
            by_chain.shape[0] * by_chain.shape[1],
        )

        samples = by_chain.reshape(-1, by_chain.shape[-1])
        if unconstrained:
            unit = 1.0 / (1.0 + np.exp(-samples))
            samples_physical = np.array([self._denormalize(pipeline, u) for u in unit])
        else:
            samples_physical = samples

        # Run the emulated pipeline at each sample for the output columns
        logp, priors, extras = [], [], []
        for sample in samples_physical:
            try:
                r = ctx.emulated.run(sample)
                logp.append(r.post * tempering)
                priors.append(r.prior)
                extras.append(r.extra)
            except Exception:
                logp.append(-np.inf)
                priors.append(-np.inf)
                extras.append([np.nan] * pipeline.number_extra)
        logp = np.asarray(logp, dtype=float)

        theta = np.asarray(samples_physical, dtype=np.float64)
        logger.info(
            f"NUTS sampling took {sampling_time:.1f} seconds "
            f"({len(theta)} samples from {n_chains} chain(s))"
        )
        return Chain(
            theta=theta,
            unit=np.array([pipeline.normalize_vector_to_prior(p) for p in theta]),
            logpost=logp / tempering,
            tempered_logpost=logp,
            tempering=float(tempering),
            log_weights=np.zeros(len(theta)),
            priors=priors,
            extras=extras,
            sampler=self.name,
            diagnostics=diagnostics,
            sampling_time=sampling_time,
        )

    # ------------------------------------------------------------------
    # The differentiable target
    # ------------------------------------------------------------------

    @staticmethod
    def _likelihood_contexts(emulators: Dict[str, Any], data_vectors, data_inv_covariance):
        """Pair each trained emulator with its data vector and inverse covariance.

        One context per CosmoSIS likelihood. With ``spectrum_emulators=T`` the
        likelihood's emulator is a ``CompositeSpectrumEmulator``: the probe
        networks fill disjoint slices of one theory vector, and chi2 uses the
        *full* inverse covariance (including cross-probe blocks).
        """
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

    @staticmethod
    def _log_prior(pipeline, physical, jnp):
        """Differentiable log prior over the varied parameters."""
        log_prior = 0.0
        for i, param in enumerate(pipeline.varied_params):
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

    def _log_posterior(self, pipeline, physical, contexts, tempering, jnp):
        """Tempered log posterior from the emulators, differentiable in JAX.

        Independent chi2 terms are only summed across separate CosmoSIS
        likelihoods, never across the spectra of one likelihood.
        """
        varied_names = [str(p) for p in pipeline.varied_params]
        log_like = 0.0
        for context in contexts:
            theory = context["emulator"].predict_vector(physical, varied_names, jnp)
            diff = theory - context["data_vector"]
            log_like = log_like - 0.5 * diff @ context["inv_covariance"] @ diff
        return (log_like + self._log_prior(pipeline, physical, jnp)) * tempering

    def _log_density(self, pipeline, coords, contexts, tempering, jnp):
        """Log density in the coordinates NUTS samples.

        In physical space this is the tempered posterior. In the unit cube
        (where u is the prior CDF of each parameter) the prior is already in
        the transform, since dx/du = 1/p(x); so the unit-cube density of the
        tempered target (L p)^T is (L p)^T / p.
        """
        if not self.settings.sample_unit_space:
            return self._log_posterior(pipeline, coords, contexts, tempering, jnp)
        physical = self._unit_to_physical(pipeline, coords, jnp)
        log_post = self._log_posterior(pipeline, physical, contexts, tempering, jnp)
        return log_post - self._log_prior(pipeline, physical, jnp)

    @staticmethod
    def _unit_to_physical(pipeline, unit, xp):
        """Map unit-cube coordinates to physical values by inverse prior CDF.

        Matches ``pipeline.denormalize_vector_from_prior``. (A linear map
        between the limits would be wrong for Gaussian priors on nuisance
        parameters.) Differentiable with ``xp=jax.numpy``.
        """
        if xp is np:
            from scipy.special import ndtr, ndtri
        else:
            from jax.scipy.special import ndtr, ndtri

        # Stay inside (0, 1) for the edges of uniform priors and for ndtri
        unit = xp.clip(unit, 1e-7, 1.0 - 1e-7)
        pieces = []
        for i, param in enumerate(pipeline.varied_params):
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

    @staticmethod
    def _denormalize(pipeline, unit: np.ndarray) -> np.ndarray:
        """``denormalize_vector_from_prior`` after clipping to the unit cube."""
        return pipeline.denormalize_vector_from_prior(_clip_unit_cube(unit))

    def _verify_gradients(self, ctx: SamplingContext, test_coords: np.ndarray,
                          contexts, tempering: float) -> None:
        """Compare autodiff gradients of the NUTS target with finite differences,
        and the JAX log posterior with the emulated pipeline's."""
        import jax
        import jax.numpy as jnp
        pipeline = ctx.pipeline

        def log_density(coords):
            return self._log_density(pipeline, coords, contexts, tempering, jnp)

        test_coords = np.asarray(test_coords, dtype=np.float64)
        _, grad = jax.value_and_grad(log_density)(jnp.asarray(test_coords))
        grad = np.asarray(grad)

        eps = 1e-6
        grad_fd = np.zeros_like(test_coords)
        for i in range(test_coords.size):
            step = np.zeros_like(test_coords)
            step[i] = eps
            grad_fd[i] = (float(log_density(test_coords + step))
                          - float(log_density(test_coords - step))) / (2 * eps)

        if self.settings.sample_unit_space:
            physical = np.asarray(self._unit_to_physical(pipeline, test_coords, np), dtype=float)
        else:
            physical = test_coords
        pipeline_post = ctx.emulated.run(physical).post * tempering
        jax_post = float(self._log_posterior(pipeline, jnp.asarray(physical), contexts,
                                             tempering, jnp))

        logger.info("=" * 60)
        logger.info("NUTS gradient check")
        logger.info(f"Log posterior (JAX emulator): {jax_post:.6f}")
        logger.info(f"Log posterior (emulated pipeline): {pipeline_post:.6f}")
        logger.info("Parameter | Autodiff gradient | Finite-difference gradient | Relative error")
        max_rel_error = 0.0
        for i, param in enumerate(pipeline.varied_params):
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

    def _diagnostics(self, pipeline, stats: Dict[str, Any], n_divergent: int,
                     n_samples: int) -> Dict[str, Any]:
        """Log and return R-hat, effective sample size and divergences."""
        stats = stats["Param:0"] if "Param:0" in stats else next(iter(stats.values()))
        r_hat = np.atleast_1d(np.asarray(stats["r_hat"], dtype=float))
        n_eff = np.atleast_1d(np.asarray(stats["n_eff"], dtype=float))
        logger.info("NUTS diagnostics (coordinates as sampled):")
        for i, param in enumerate(pipeline.varied_params):
            logger.info(f"  {str(param):30s} r_hat={r_hat[i]:.3f}  n_eff={n_eff[i]:.0f}")
        logger.info(f"  divergent transitions: {n_divergent} of {n_samples}")
        return {
            "max_r_hat": float(np.nanmax(r_hat)),
            "min_n_eff": float(np.nanmin(n_eff)),
            "n_divergent": n_divergent,
            "n_samples": n_samples,
        }

    # ------------------------------------------------------------------
    # Starting points and mass matrix
    # ------------------------------------------------------------------

    def _pilot_chain(self, ctx: SamplingContext) -> Optional[Chain]:
        """An earlier chain to start from and set the initial mass matrix.

        In order of preference: the previous ROSE round's chain; the
        ``nuts_pilot_chain`` file; and, when training from scratch, the
        latest ``*_tempering_*_iteration_*.txt`` chain file near the output.
        """
        previous = ctx.previous_chain
        if previous is not None and len(previous) > 0 and len(previous.logpost) == len(previous):
            t = previous.tempering
            t_str = f"{float(t):.4g}" if t is not None and np.isfinite(float(t)) else "?"
            logger.info(
                f"NUTS/NumPyro pilot: using in-memory ROSE chain "
                f"(n={len(previous)}, tempering={t_str})"
            )
            return previous

        path = str(self.settings.pilot_chain or "").strip()
        source = "nuts_pilot_chain"
        if path and not os.path.exists(path):
            logger.warning(
                f"{source} not found: {path} "
                "(check spelling; will try latest tempered chain if available)"
            )
            path = ""
        if not path and not ctx.trained_before:
            path = _find_latest_tempered_chain_file(ctx)
            source = "latest tempered ROSE chain"
            if path:
                logger.info(f"trained_before=F: auto-selected pilot chain for NumPyro/NUTS: {path}")
        if not path:
            return None

        chain = _load_chain_file(ctx.pipeline, path, source)
        if chain is None and not ctx.trained_before:
            # Last resort: another tempered file if the explicit path failed.
            alt = _find_latest_tempered_chain_file(ctx)
            if alt and os.path.abspath(alt) != os.path.abspath(path):
                chain = _load_chain_file(ctx.pipeline, alt, "latest tempered ROSE chain")
        return chain

    def _initial_inverse_mass(self, ctx: SamplingContext, pilot: Optional[Chain],
                              unconstrained: bool) -> Optional[np.ndarray]:
        """Starting inverse mass matrix from the pilot chain, if any.

        It is the chain's variance (diagonal) or covariance (dense) in the
        coordinates NUTS samples; NumPyro keeps adapting it during warm-up.
        """
        mass_matrix = self.settings.mass_matrix
        if mass_matrix == "none" or pilot is None:
            return None
        samples = pilot.unit if self.settings.sample_unit_space else pilot.theta
        samples = np.asarray(samples, dtype=np.float64)
        if samples.ndim != 2 or samples.shape[0] < max(20, samples.shape[1] + 5):
            return None
        if unconstrained:
            samples = _logit_unit_cube(samples)
        max_rows = 5000
        if samples.shape[0] > max_rows:
            rng = np.random.default_rng(ctx.seed or 0)
            samples = samples[rng.choice(samples.shape[0], size=max_rows, replace=False)]
        if mass_matrix == "dense":
            cov = np.atleast_2d(np.cov(samples, rowvar=False))
            logger.info("NUTS: initial dense mass matrix from the previous chain")
            # Keep it positive definite
            return cov + 1e-10 * np.eye(cov.shape[0])
        logger.info("NUTS: initial diagonal mass matrix from the previous chain")
        return np.maximum(np.var(samples, axis=0), 1e-12)

    def _initial_states(self, ctx: SamplingContext, pilot: Optional[Chain],
                        n_chains: int) -> List[np.ndarray]:
        """Initial NUTS states in the sampling coordinate (unit or physical).

        Prefer the highest-posterior points of the pilot chain; starting
        from a random point is a common way for HMC to stick in a bad basin.
        Otherwise use the latest training points, or prior draws for a
        pre-trained emulator.
        """
        pipeline = ctx.pipeline
        unit_space = self.settings.sample_unit_space
        ndim = ctx.ndim
        starts = []
        if pilot is not None and len(pilot) > 0:
            pool = pilot.unit if unit_space else pilot.theta
            logpost = pilot.logpost
            order = np.argsort(np.asarray(logpost, dtype=float))[::-1]
            rng = np.random.default_rng(ctx.seed or 0)
            for i in range(n_chains):
                base = np.asarray(pool[order[i % len(order)]], dtype=np.float64)
                # Tiny jitter so multi-chain starts are not identical.
                if unit_space:
                    starts.append(np.clip(base + 1e-3 * rng.normal(size=ndim), 1e-6, 1.0 - 1e-6))
                else:
                    widths = np.asarray(
                        [float(p.limits[1] - p.limits[0]) for p in pipeline.varied_params],
                        dtype=np.float64,
                    )
                    starts.append(base + 1e-3 * widths * rng.normal(size=ndim))
            t = pilot.tempering
            t_str = f"{float(t):.4g}" if t is not None and np.isfinite(float(t)) else "?"
            logger.info(
                f"NUTS/NumPyro init: {n_chains} start(s) from top points of "
                f"latest tempered chain (tempering={t_str}, n={len(pool)}, "
                f"max logpost={float(logpost[order[0]]):.3g})"
            )
            return starts

        if ctx.trained_before:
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
            if ctx.trained_before:
                # randomized_start() returns physical prior draws
                physical = np.asarray(pipeline.randomized_start(), dtype=np.float64)
                if unit_space:
                    starts.append(np.asarray(pipeline.normalize_vector_to_prior(physical),
                                             dtype=np.float64))
                else:
                    starts.append(physical)
                continue
            if ctx.training_set is not None and len(ctx.training_set) > 0:
                unit = np.asarray(ctx.training_set.unit[-(i + 1)], dtype=np.float64)
            else:
                start = np.array([p.start for p in pipeline.varied_params], dtype=float)
                unit = np.asarray(pipeline.normalize_vector_to_prior(start), dtype=np.float64)
            if unit_space:
                starts.append(unit)
            else:
                starts.append(np.asarray(self._denormalize(pipeline, unit), dtype=np.float64))
        logger.info(
            f"NUTS init: {n_chains} start(s) from training/pipeline "
            f"(no usable tempered posterior ranking)"
        )
        return [np.asarray(x, dtype=np.float64) for x in starts]


def _find_latest_tempered_chain_file(ctx: SamplingContext) -> str:
    """The highest-iteration ``*_tempering_*_iteration_*.txt`` near the output."""
    search_dirs = []
    base = getattr(ctx.output, "filename_base", None) if ctx.output is not None else None
    if base:
        search_dirs.append(os.path.dirname(os.path.abspath(base)) or ".")
    save_dir = str(ctx.save_dir or "").strip()
    if save_dir:
        # Chains live next to the save directory, not inside it.
        parent = os.path.dirname(os.path.abspath(save_dir))
        if parent:
            search_dirs.append(parent)
        search_dirs.append(os.path.abspath(save_dir))
    search_dirs.append(os.path.abspath("."))

    candidates = []
    seen = set()
    pattern = re.compile(r"tempering_([0-9eE.+-]+)_iteration_(\d+)", re.IGNORECASE)
    for d in search_dirs:
        if not d or d in seen or not os.path.isdir(d):
            continue
        seen.add(d)
        for path in glob.glob(os.path.join(d, "*tempering_*_iteration_*.txt")):
            m = pattern.search(os.path.basename(path))
            if not m:
                continue
            try:
                candidates.append((int(m.group(2)), float(m.group(1)), path))
            except ValueError:
                continue
    if not candidates:
        return ""
    # Prefer highest ROSE iteration; tie-break on largest tempering.
    candidates.sort(key=lambda t: (t[0], t[1]))
    return candidates[-1][2]


def _load_chain_file(pipeline: Any, path: str, source: str) -> Optional[Chain]:
    """A CosmoSIS text chain as a Chain (parameters and posterior only)."""
    try:
        with open(path) as f:
            header = None
            for line in f:
                if line.startswith("#") and "--" in line and "prior" in line:
                    header = line[1:].strip().split()
                    break
        if not header:
            raise ValueError("no parameter header found")
        data = np.loadtxt(path, ndmin=2)
        cols = {name: i for i, name in enumerate(header)}
        varied = [str(p) for p in pipeline.varied_params]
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
    except Exception as exc:
        logger.warning(f"Failed to load {source} '{path}': {exc}")
        return None

    logger.info(
        f"Loaded {source} ({len(physical)} samples) from {path} "
        f"for NUTS/NumPyro init / mass matrix"
    )
    return Chain(
        theta=physical,
        unit=np.array([pipeline.normalize_vector_to_prior(p) for p in physical]),
        logpost=logpost,
        # The file's tempering is not known
        tempered_logpost=logpost,
        tempering=float("nan"),
        log_weights=np.zeros(len(physical)),
    )
