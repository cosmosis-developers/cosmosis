"""
ROSE: Rapid Online Sampling Emulator for CosmoSIS

An iterative sampler that replaces a slow pipeline with neural-network
emulators trained during the run. Each round ("iteration"):

1. runs the full pipeline at new training points: a Latin hypercube over
   the prior in the first round, then points in the high-posterior region of
   the previous round's chain;
2. trains one emulator per likelihood on all the training points so far;
3. samples the emulated posterior with emcee, tempered (flattened) in all
   but the final round, where ``final_sampler`` samples the full posterior.

The final round can also test the emulator on held-out full-pipeline points
and retrain until it is accurate enough (see rose_emulation/convergence.py).

The pieces are in rose_emulation/: settings.py reads the options, data.py
holds the training sets and chains, training_points.py chooses where to run
the pipeline, pipeline_setup.py and emulators.py build the emulated pipeline
and its emulators, and sampling.py and nuts.py sample it.
"""

import logging
import os
import time
from typing import Optional

import numpy as np

from .. import ParallelSampler

from .rose_emulation import utils as utils_module
from .rose_emulation.chain_output import ChainWriter
from .rose_emulation.checkpoint import (
    save_checkpoint,
    load_checkpoint,
    restore_random_state,
    EVALUATED,
    COMPLETE,
)
from .rose_emulation.convergence import RoseConvergenceMixin
from .rose_emulation.data import PointSet
from .rose_emulation.emulators import EmulatorSet
from .rose_emulation.evaluation import evaluate_points
from .rose_emulation.pipeline_setup import EmulatedPipeline
from .rose_emulation.sampling import EmceeSampler, SamplingContext, make_final_sampler
from .rose_emulation.settings import check_rose_dependencies, read_settings
from .rose_emulation.summary import write_run_summary
from .rose_emulation.training_points import (
    latin_hypercube_design,
    hpd_design,
    remove_outliers,
    resample_design,
    save_datasets,
)

logger = logging.getLogger(__name__)


class RoseSampler(ParallelSampler, RoseConvergenceMixin):
    """Emulator-accelerated sampler for CosmoSIS; see the module docstring.

    State carried between rounds (and saved in checkpoints):
        training_set: Every full-pipeline evaluation used for training
        test_set: Held-out full-pipeline evaluations, collected in the
            final round to test the emulator
        chain: The latest chain
        kl_previous: Summaries of the previous chain for the KL diagnostic
    """

    parallel_output = False
    # CosmoSIS passes [runtime] resume through to [rose] resume, and ROSE
    # resumes from its own checkpoint (see rose_emulation/checkpoint.py).
    internal_resume = True
    sampler_outputs = [("prior", float), ("tempered_post", float), ("post", float)]

    def config(self) -> None:
        """Read the options and set up the samplers and run state."""
        check_rose_dependencies()
        self.settings = read_settings(self)
        settings = self.settings
        self.ndim = len(self.pipeline.varied_params)
        self.converged = False

        if settings.final_sampler == "nautilus":
            # Nautilus samples are weighted; the column is in every chain file
            if self.output is not None:
                self.output.add_column("log_weight", float)
        if settings.final_sampler == "nuts" and settings.nuts.chain_method == "parallel" \
                and settings.nuts.num_chains > 1:
            # Parallel chains on a CPU need one JAX device per chain, which has
            # to be set up before JAX first starts. This changes how XLA uses
            # the CPU, so the emulator training rounds will not be
            # bit-for-bit the same as with the other chain methods.
            utils_module.import_jax()
            import numpyro
            numpyro.set_host_device_count(settings.nuts.num_chains)

        self.tempered_sampler = EmceeSampler(settings.emcee)
        self.final_sampler = make_final_sampler(settings, self.tempered_sampler)
        self.chain_writer = ChainWriter(
            self.output, write_log_weight=settings.final_sampler == "nautilus"
        )
        self._timing_file = os.path.join(self.save_dir, "rose_timing.txt")

        # Run state. The emulated pipeline needs a full-pipeline run, so it
        # is set up at the start of the first round (see setup_emulation).
        self.iterations = 0
        self.emulated: Optional[EmulatedPipeline] = None
        self.emulators: Optional[EmulatorSet] = None
        self.training_set: Optional[PointSet] = None
        self.test_set: Optional[PointSet] = None
        self.pruned_training = None
        self.chain = None
        self.hpd_chain = None
        self.kl_previous = {}
        self.convergence_results = {}
        self.last_emulator_kl = None

        # Let the module-level functions sent to pool workers find this sampler
        utils_module.set_sampler(self)

        # Resume from a checkpoint (written when save_output = all)
        self._round_evaluated = False
        if settings.resume and not settings.emulation.trained_before:
            load_checkpoint(self)

        logger.info(f"RoseSampler configured with {self.ndim} parameters, "
                    f"{self.max_iterations} iterations, initial training size "
                    f"{settings.training.initial_size}")

    @property
    def max_iterations(self) -> int:
        return self.settings.training.iterations

    @property
    def save_dir(self) -> str:
        return self.settings.output.save_dir

    def setup_emulation(self) -> None:
        """Run the full pipeline at the starting point and build the emulated one."""
        self.emulated = EmulatedPipeline(
            self.pipeline, self.settings.emulation, self.settings.training.chi2_cut_off
        )
        self.emulators = EmulatorSet(
            self.emulated, self.settings.network, self.settings.emulation, self.save_dir
        )

    def is_converged(self) -> bool:
        return self.iterations >= self.max_iterations

    # ------------------------------------------------------------------
    # One round
    # ------------------------------------------------------------------

    def execute(self) -> None:
        """Run one round: get the emulator ready, then sample with it."""
        if self.settings.emulation.trained_before:
            time_points, time_training = self._load_pretrained_emulator()
        else:
            time_points, time_training = self._train_round_emulator()

        final_round = self.iterations == self.max_iterations - 1
        tempering = 1.0 if final_round else float(self.settings.training.tempering[self.iterations])
        logger.info(f"Running MCMC with tempering {tempering} (iteration {self.iterations + 1})")
        self.chain_writer.start_round()

        # In the final round, test the new emulator on the held-out points.
        # The retrain loop this can start may already run the final chain.
        if final_round and self.run_convergence_tests():
            logger.info(
                "Skipping post-convergence final_sampler call; the convergence "
                "loop already produced the last untempered chain."
            )
            time_sampling = 0.0
        else:
            sampler = self.final_sampler if final_round else self.tempered_sampler
            logger.info(f"Using {sampler.name} for sampling")
            time_sampling = self._run_sampler(sampler, tempering)
            self.record_iteration_kl()

        self._append_timing_row(self.iterations + 1, time_points, time_training, time_sampling)
        self.iterations += 1

        if self.is_converged():
            write_run_summary(self)
        elif self.settings.output.save_all and not self.settings.emulation.trained_before:
            # Keep this round's chain under its own name now, rather than
            # when the next round starts, in case the run is resumed.
            suffix = self._previous_round_suffix()
            if suffix:
                self.chain_writer.copy(suffix)
            save_checkpoint(self, COMPLETE)

    def _load_pretrained_emulator(self):
        """Load the emulator given by load_emu_filename, and go straight to
        the final round."""
        self.setup_emulation()
        logger.info("Using pre-trained emulator, proceeding to final sampling")
        self.emulators.load()
        # Matches the path pool workers are given, so the master does not reload
        self.emulators.loaded_path = self.emulators.worker_path()
        self.iterations = self.max_iterations - 1
        return 0.0, 0.0

    def _train_round_emulator(self):
        """Run the full pipeline at this round's new points, and retrain.

        Returns the time taken by each of the two steps.
        """
        t0 = time.perf_counter()
        if self.emulated is None:
            # First round, or the first round after resuming
            self.setup_emulation()
        restore_random_state(self)
        if self._round_evaluated:
            logger.info("Using this round's training points from the checkpoint")
            self._round_evaluated = False
        else:
            if self.iterations == 0:
                self._evaluate_initial_points()
            else:
                self._evaluate_new_points()
            if self.settings.output.save_all:
                save_checkpoint(self, EVALUATED)
        time_points = time.perf_counter() - t0

        logger.info(f"Training emulator (iteration {self.iterations + 1}/{self.max_iterations})")
        t1 = time.perf_counter()
        self.emulators.train(self.training_set, self.iterations + 1, self.iterations + 1)
        return time_points, time.perf_counter() - t1

    def _sampling_context(self) -> SamplingContext:
        return SamplingContext(
            pipeline=self.pipeline,
            emulated=self.emulated,
            emulators=self.emulators,
            emulation=self.settings.emulation,
            pool=self.pool,
            seed=self.settings.training.seed,
            output=self.output,
            save_dir=self.save_dir,
            training_set=self.training_set,
            previous_chain=self.chain,
        )

    def _run_sampler(self, sampler, tempering: float, label: Optional[str] = None) -> float:
        """Sample the emulated posterior, make the result the current chain
        and write it to the output.

        Returns the sampling time, which excludes writing the chain.
        """
        chain = sampler.run(self._sampling_context(), tempering)
        self.chain = chain
        self.chain_writer.write(chain, archive_suffix=self._previous_round_suffix(), label=label)
        return chain.sampling_time

    def _previous_round_suffix(self) -> Optional[str]:
        """The file suffix for the previous round's tempered chain, if it is kept."""
        if self.settings.output.save_all and 0 < self.iterations < self.max_iterations:
            t = self.settings.training.tempering[self.iterations - 1]
            return f"_tempering_{t}_iteration_{self.iterations}"
        return None

    # ------------------------------------------------------------------
    # Training and test points
    # ------------------------------------------------------------------

    def _evaluate_initial_points(self) -> None:
        """Start the training set from a Latin hypercube over the prior,
        keeping points with chi2 below chi2_cut_off."""
        settings = self.settings.training
        logger.info("Generating initial training sample")
        theta, unit = latin_hypercube_design(self.pipeline, settings.initial_size, settings.seed)
        logger.info(f"Generated {len(theta)} parameter combinations")
        logger.info(f"Parallelization enabled: {self.pool is not None}")

        start = time.perf_counter()
        results = evaluate_points(self, theta)
        logger.info(f"Initial sample evaluation took {time.perf_counter() - start:.1f} seconds")

        points = PointSet.from_results(results, theta, unit)
        if points is None:
            raise RuntimeError("No valid pipeline evaluations in initial sample")
        chi2 = -2 * points.likes
        logger.info(f"Data vector shapes per likelihood: "
                    f"{ {name: v.shape for name, v in points.data_vectors.items()} }")
        logger.info(f"Chi2 range: [{chi2.min():.1f}, {chi2.max():.1f}]")
        keep = chi2 < settings.chi2_cut_off
        n_kept = int(keep.sum())
        self.training_set = points.subset(keep, points_per_iteration=np.array([n_kept]))
        logger.info(f"Kept {n_kept}/{len(results)} samples after chi2 < "
                    f"{settings.chi2_cut_off} filter")
        if n_kept < 0.8 * settings.initial_size:
            # e.g. points rejected by additional priors, such as w0+wa<0
            logger.warning(f"Only {n_kept} samples passed chi2 filter, but need "
                           f"at least {0.8 * settings.initial_size} (80% of initial "
                           "size) --> increase the initial size")
        self.test_set = PointSet.empty(self.ndim, self.emulated.sizes)

    def _evaluate_new_points(self) -> None:
        """Add training points from the previous chain's high-posterior region.

        In the final round, also collect the held-out test points, prune
        training outliers if asked, and save the datasets.
        """
        settings = self.settings.training
        final_round = self.iterations == self.max_iterations - 1
        theta, unit = resample_design(self.chain, settings.resample_size, settings,
                                      self.pipeline, self.iterations)

        # Test points are collected only once, in the last round, from the
        # credible region of the previous round's chain.
        collect_test = final_round and settings.final_test_size > 0
        if collect_test:
            test_seed = None if settings.seed is None else settings.seed + self.iterations + 101
            theta_test, unit_test = hpd_design(self.chain, settings.final_test_size, settings,
                                               self.pipeline, seed=test_seed)
            logger.info(
                f"Collecting {len(theta_test)} stratified volume-LH test points "
                f"from the {settings.test_credible_fraction:.0%} tempered HPD "
                "(final training iteration)"
            )
        logger.info(f"Running exact pipeline on {len(theta)} training + "
                    f"{len(theta_test) if collect_test else 0} test samples")

        start = time.perf_counter()
        results = evaluate_points(self, theta)
        if collect_test:
            results_test = evaluate_points(self, theta_test)
        logger.info(f"Sample evaluation took {time.perf_counter() - start:.1f} seconds")

        self._add_to_training_set(results, theta, unit)
        if collect_test:
            new_test = PointSet.from_results(results_test, theta_test, unit_test)
            if new_test is None:
                logger.warning("No valid results in test sample update")
            else:
                self.test_set = self.test_set.extend(new_test)

        if final_round:
            if settings.remove_outliers:
                self.training_set, self.pruned_training = remove_outliers(
                    self.training_set, settings
                )
            if self.settings.output.save_all:
                self._save_datasets()

    def _add_training_points(self, n_points: int) -> int:
        """Run the pipeline at ``n_points`` new points from the current
        chain's high-posterior region, and add them to the training set.

        Used by the final-round retrain loop. Returns how many were added.
        """
        seed = self.settings.training.seed
        theta, unit = hpd_design(
            self.chain, n_points, self.settings.training, self.pipeline,
            seed=None if seed is None else seed + 4242 + self.emulators.version,
        )
        results = evaluate_points(self, theta)
        before = len(self.training_set)
        self._add_to_training_set(results, theta, unit)
        return len(self.training_set) - before

    def _add_to_training_set(self, results, theta, unit) -> None:
        new_points = PointSet.from_results(results, theta, unit)
        n_new = 0 if new_points is None else len(new_points)
        if n_new < 0.8 * self.settings.training.resample_size:
            # e.g. points rejected by additional priors, such as w0+wa<0
            logger.warning(f"Only {n_new} samples passed chi2 filter, but need "
                           f"at least {0.8 * self.settings.training.resample_size} "
                           "(80% of resample size) --> increase the resample size")
        if new_points is not None:
            self.training_set = self.training_set.extend(new_points)

    def _save_datasets(self) -> None:
        emulation = self.settings.emulation
        save_datasets(
            self.save_dir, self.training_set, self.test_set, self.pruned_training,
            [str(p) for p in self.pipeline.varied_params],
            {
                # Written as lists, for compatibility with earlier files
                "fixed_keys": [str(list(k)) for k in emulation.fixed_keys] or "",
                "output_keys": [str(list(k)) for k in emulation.keys] or "data_vector",
                "fixed_features": self.emulated.fixed_vector,
                "sizes": self.emulated.sizes,
            },
        )

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def _append_timing_row(self, iteration: int, time_training_set_s: float,
                           time_train_emulator_s: float, time_sampling_s: float) -> None:
        """Append one timing row to ``rose_timing.txt``."""
        write_header = not os.path.isfile(self._timing_file)
        with open(self._timing_file, "a") as f:
            if write_header:
                f.write("iteration\ttime_training_set_s\ttime_train_emulator_s\ttime_sampling_s\n")
            f.write(f"{iteration}\t{time_training_set_s:.6f}\t"
                    f"{time_train_emulator_s:.6f}\t{time_sampling_s:.6f}\n")
        logger.info(
            f"Timing saved to {self._timing_file} "
            f"(iteration={iteration}, training_set={time_training_set_s:.1f}s, "
            f"train_emu={time_train_emulator_s:.1f}s, sampling={time_sampling_s:.1f}s)"
        )
