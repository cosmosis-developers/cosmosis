"""
Convergence tests for the ROSE sampler.

Just before the final sampling stage, the sampler collects a set of test points
from the tempered HPD of the one-before-last MCMC chain. This module runs
diagnostics on those test points using the freshly trained emulator:

(a) Emulator accuracy on all emulated modes: relative-error percentiles between
    the emulated data vectors and the true full-pipeline data vectors, plus a
    covariance-normalized residual ``|emu - truth| / sqrt(diag(C))``.
(b) Delta chi^2 on the held-out test set, including debiased scatter metrics
    ``MAD(Δχ² - median)``, ``std(Δχ² - median)``, ``max|Δχ² - median|``, and
    ``frac(|Δχ² - median| < 2)``, written to ``rose_convergence.txt``.
    ``mad_pass`` requires ``MAD(r) <= delta_chi2_mad_threshold`` and, when
    ``delta_chi2_max_abs_r > 0``, also ``max|r| <= delta_chi2_max_abs_r``.
(c) Optional final-stage retrain loop (``kl_convergence = T``): the test set
    stays held out; new HPD training points are added until the MAD criterion
    (and optionally chain-based KL on ``kl_params``) is met. Passive
    importance-reweighted KL between consecutive emulators is logged to
    ``rose_kl.txt``.

Separately, a per-iteration KL diagnostic is computed after every MCMC stage
(see ``record_iteration_kl``): symmetric Gaussian and k-NN KL between
consecutive chains after untempering, for all parameters and for the
selected ``kl_params`` subspace, in ``rose_kl.txt``.

All numeric results are written to ``{save_dir}/convergence`` and, when
matplotlib is available, summary figures are saved alongside them.
"""

import logging
import os
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

from . import kl
from .data import Chain

logger = logging.getLogger(__name__)

# Percentile levels reported for the emulator accuracy test.
_ACCURACY_PERCENTILES = (68.0, 95.0, 99.0, 99.9)
NAN = float("nan")


class RoseConvergenceMixin:
    """Final-round diagnostics for :class:`RoseSampler`.

    Uses the sampler's ``settings``, ``test_set``, ``chain``, ``emulated``
    and ``emulators``, and its methods for adding training points, training
    and sampling.
    """

    def run_convergence_tests(self) -> bool:
        """Run the held-out tests, and the retrain loop if enabled.

        Called in the final round after the emulator has been trained but
        before the final sampling. Does nothing if there are no test points
        (e.g. ``final_test_size = 0``).

        Returns:
            True if the retrain loop already ran the final, untempered chain
            (``kl_convergence_chain = T``), so no more sampling is needed.
        """
        if self.test_set is None or len(self.test_set) == 0:
            logger.warning(
                "No test points available; skipping convergence tests. "
                "Set final_test_size > 0 to enable them."
            )
            return False
        if not self.emulators.emulators:
            logger.warning("No trained emulator available; skipping convergence tests.")
            return False

        logger.info(f"Running convergence tests on {len(self.test_set)} held-out test points")
        settings = self.settings.convergence
        self.convergence_dir = os.path.join(self.save_dir, "convergence")
        os.makedirs(self.convergence_dir, exist_ok=True)

        self.convergence_results = {}
        # The last tempered chain, kept for drawing new training points and
        # as the reference for KL estimates while untempered chains are run.
        self.hpd_chain = self.chain

        emu_version = self.emulators.version
        self.convergence_results["accuracy"] = self._test_emulator_accuracy(emu_version)
        dchi2 = self._test_delta_chi2(emu_version)
        self.convergence_results["delta_chi2"] = dchi2

        final_chain_sampled = False
        if dchi2["mad_pass"] or not settings.kl_convergence:
            if dchi2["mad_pass"]:
                logger.info(
                    f"Debiased Δχ² MAD={dchi2['mad_r']:.4g} <= threshold {settings.delta_chi2_mad_threshold:.4g}; emulator accurate enough "
                    "(no extra retrain).",
                )
                reason = "mad_pass"
            else:
                logger.info(
                    "kl_convergence = F; skipping extra retrain "
                    f"(MAD not passed: MAD={dchi2['mad_r']:.4g} > {settings.delta_chi2_mad_threshold:.4g}).",
                )
                reason = "kl_convergence_disabled"
            # Still log IW KL vs the previous emulator for the record.
            self._log_iw_emu_for_version(emu_version)
            self._append_rose_convergence_row(emu_version, dchi2, NAN, NAN, False, 0)
            self.kl_converged = dchi2["mad_pass"]
            self.convergence_results["kl"] = {
                "converged": self.kl_converged,
                "reason": reason,
                "n_retrain": 0,
            }
        else:
            logger.info(
                "Final-stage convergence loop enabled (kl_convergence = T, "
                f"kl_convergence_chain = {settings.kl_convergence_chain})",
            )
            self.convergence_results["kl"], final_chain_sampled = (
                self._run_final_convergence_loop(dchi2)
            )

        self._save_convergence_results()
        return final_chain_sampled

    # ------------------------------------------------------------------
    # (a) Emulator accuracy on all emulated modes
    # ------------------------------------------------------------------
    def _test_emulator_accuracy(self, emu_version: int) -> Dict[str, Any]:
        """Relative-error percentiles between emulated and true data vectors."""
        test_set = self.test_set
        X = {name: test_set.theta[:, i] for i, name in enumerate(self.emulators.param_names)}
        tag = _version_tag(emu_version)

        results: Dict[str, Any] = {}
        for name in self.emulated.likelihood_names:
            emu = self.emulators.emulators[name]
            predictions = np.atleast_2d(emu.predict(X))
            truth = np.asarray(test_set.data_vectors[name])
            if predictions.shape != truth.shape:
                logger.warning(
                    f"[{name}] Emulator prediction shape {predictions.shape} does not match test data "
                    f"vector shape {truth.shape}; skipping accuracy test for this likelihood.",
                )
                continue

            with np.errstate(divide="ignore", invalid="ignore"):
                rel_error = np.abs((predictions - truth) / truth)
            rel_error = np.where(np.isfinite(rel_error), rel_error, np.nan)

            sigma = self._data_vector_sigma(name, n_modes=truth.shape[1])
            with np.errstate(divide="ignore", invalid="ignore"):
                rel_cov_error = np.abs((predictions - truth) / sigma)
            rel_cov_error = np.where(np.isfinite(rel_cov_error), rel_cov_error, np.nan)

            percentiles = np.nanpercentile(rel_error, _ACCURACY_PERCENTILES, axis=0)
            cov_percentiles = np.nanpercentile(rel_cov_error, _ACCURACY_PERCENTILES, axis=0)
            result = {
                "modes": np.asarray(getattr(emu, "modes", np.arange(truth.shape[1]))),
                "percentile_levels": np.array(_ACCURACY_PERCENTILES),
                "percentiles": percentiles,
                "median_rel_error": float(np.nanmedian(rel_error)),
                "max_rel_error": float(np.nanmax(rel_error)),
                "cov_percentiles": cov_percentiles,
                "median_rel_cov_error": float(np.nanmedian(rel_cov_error)),
                "max_rel_cov_error": float(np.nanmax(rel_cov_error)),
            }
            results[name] = result

            logger.info(
                f"[{name}] Accuracy on {len(truth)} test points ({tag}): median rel. error={result['median_rel_error']:.3g}, "
                f"68%={float(np.nanmax(percentiles[0])):.3g}, 95%={float(np.nanmax(percentiles[1])):.3g}, 99%={float(np.nanmax(percentiles[2])):.3g} (max mode-wise)",
            )
            logger.info(
                f"[{name}] Cov-normalized accuracy ({tag}): median={result['median_rel_cov_error']:.3g}, "
                f"68%={float(np.nanmax(cov_percentiles[0])):.3g}, 95%={float(np.nanmax(cov_percentiles[1])):.3g}, 99%={float(np.nanmax(cov_percentiles[2])):.3g} (max mode-wise)",
            )
            self._plot_accuracy(name, result, tag, cov=False)
            self._plot_accuracy(name, result, tag, cov=True)
        return results

    def _data_vector_sigma(self, name: str, n_modes: int) -> Optional[np.ndarray]:
        """Return ``sqrt(diag(C))`` for likelihood ``name``, or ``None`` if unknown."""
        sigma = self.emulated.fiducial_errors.get(name)
        if sigma is None:
            inv_cov = self.emulated.inv_cov.get(name)
            if inv_cov is None:
                return None
            cov = np.linalg.inv(np.atleast_2d(np.asarray(inv_cov, dtype=float)))
            sigma = np.sqrt(np.diag(cov))
        sigma = np.asarray(sigma, dtype=float).ravel()
        if sigma.shape[0] != n_modes:
            logger.warning(
                f"[{name}] Data-vector sigma length {sigma.shape[0]} does not match {n_modes} modes; "
                "skipping covariance-normalized accuracy.",
            )
            return None
        return sigma

    # ------------------------------------------------------------------
    # (b) Delta chi^2 between true and emulated likelihoods
    # ------------------------------------------------------------------
    def _test_delta_chi2(self, emu_version: int) -> Dict[str, Any]:
        """Delta chi^2 and debiased scatter on the held-out test set."""
        settings = self.settings.convergence
        true_like = np.asarray(self.test_set.likes, dtype=float)
        emu_like = np.full(len(self.test_set), np.nan)
        for i, p in enumerate(self.test_set.theta):
            try:
                emu_like[i] = self.emulated.run(p).like
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(f"Emulated pipeline failed on test point {i}: {exc}")

        valid = np.isfinite(emu_like) & np.isfinite(true_like)
        chi2_true = -2.0 * true_like
        chi2_emu = -2.0 * emu_like
        delta_chi2 = chi2_emu - chi2_true

        valid_delta = delta_chi2[valid]
        if valid_delta.size:
            median = float(np.median(valid_delta))
            resid = valid_delta - median
            mad_r = float(np.median(np.abs(resid)))
            std_r = float(np.std(resid))
            frac_abs_r_lt_2 = float(np.mean(np.abs(resid) < 2.0))
            max_abs_r = float(np.max(np.abs(resid)))
        else:
            median = mad_r = std_r = frac_abs_r_lt_2 = max_abs_r = NAN

        thresh = float(settings.delta_chi2_mad_threshold)
        max_cap = float(settings.delta_chi2_max_abs_r)
        mad_ok = bool(np.isfinite(mad_r) and mad_r <= thresh)
        # Optional hard cap to catch rare catastrophic outliers MAD can miss.
        max_ok = bool(np.isfinite(max_abs_r) and max_abs_r <= max_cap) if max_cap > 0 else True
        mad_pass = bool(mad_ok and max_ok)

        results = {
            "delta_chi2": delta_chi2,
            "chi2_true": chi2_true,
            "chi2_emu": chi2_emu,
            "n_valid": int(valid.sum()),
            "mean": float(np.mean(valid_delta)) if valid_delta.size else NAN,
            "std": float(np.std(valid_delta)) if valid_delta.size else NAN,
            "median": median,
            "abs_median": float(np.median(np.abs(valid_delta))) if valid_delta.size else NAN,
            "abs_max": float(np.max(np.abs(valid_delta))) if valid_delta.size else NAN,
            "mad_r": mad_r,
            "std_r": std_r,
            "frac_abs_r_lt_2": frac_abs_r_lt_2,
            "max_abs_r": max_abs_r,
            "mad_threshold": thresh,
            "max_abs_r_threshold": max_cap,
            "mad_pass": mad_pass,
        }

        tag = _version_tag(emu_version)
        if max_cap > 0:
            logger.info(
                f"Delta chi^2 over {results['n_valid']} valid test points ({tag}): mean={results['mean']:.3g}, "
                f"median={median:.3g}, MAD(r)={mad_r:.3g} (thresh {thresh:.3g}), max|r|={max_abs_r:.3g} "
                f"(cap {max_cap:.3g}), std(r)={std_r:.3g}, frac(|r|<2)={frac_abs_r_lt_2:.3g}, mad_pass={mad_pass}",
            )
        else:
            logger.info(
                f"Delta chi^2 over {results['n_valid']} valid test points ({tag}): mean={results['mean']:.3g}, "
                f"median={median:.3g}, MAD(r)={mad_r:.3g}, max|r|={max_abs_r:.3g}, std(r)={std_r:.3g}, "
                f"frac(|r|<2)={frac_abs_r_lt_2:.3g}, mad_pass={mad_pass}",
            )
        self._plot_delta_chi2(results, tag)
        return results

    def _append_rose_convergence_row(self, emu_version: int, dchi2: Dict[str, Any],
                                     kl_all: float, kl_sel: float, chain_kl_pass: bool,
                                     n_train_added: int) -> None:
        """Append one row to ``{save_dir}/rose_convergence.txt``."""
        _append_row(
            os.path.join(self.save_dir, "rose_convergence.txt"),
            "emu_version\tn_test\tmad_r\tstd_r\tfrac_abs_r_lt_2\t"
            "max_abs_r\tmedian_dchi2\tmad_pass\tkl_all\tkl_sel\t"
            "chain_kl_pass\tn_train_added\n",
            f"{emu_version}\t{int(dchi2.get('n_valid', 0))}\t"
            f"{float(dchi2.get('mad_r', NAN)):.6e}\t"
            f"{float(dchi2.get('std_r', NAN)):.6e}\t"
            f"{float(dchi2.get('frac_abs_r_lt_2', NAN)):.6e}\t"
            f"{float(dchi2.get('max_abs_r', NAN)):.6e}\t"
            f"{float(dchi2.get('median', NAN)):.6e}\t"
            f"{int(bool(dchi2.get('mad_pass', False)))}\t"
            f"{float(kl_all):.6e}\t{float(kl_sel):.6e}\t"
            f"{int(bool(chain_kl_pass))}\t{int(n_train_added)}\n",
        )
        logger.info("Appended convergence diagnostics to rose_convergence.txt")

    # ------------------------------------------------------------------
    # (c) Final-stage MAD (+ optional chain KL) retrain loop
    # ------------------------------------------------------------------
    def _run_final_convergence_loop(self, initial_dchi2: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        """Retrain until the MAD and/or selected chain-KL criteria are met.

        The held-out test set is never folded into training. New points are
        drawn from the last tempered chain's HPD. With
        ``kl_convergence_chain``, an untempered ``final_sampler`` chain is
        run for each emulator, and the Jeffreys KL between consecutive ones
        on ``kl_params`` can stop the loop. Passive IW KL between consecutive
        emulators is logged to ``rose_kl.txt``.

        Returns:
            The loop's results, and whether it ran the final chain.
        """
        settings = self.settings.convergence
        threshold = float(settings.kl_threshold)
        max_retrain = int(settings.kl_max_retrain)
        use_chains = settings.kl_convergence_chain
        emu_version = self.emulators.version

        theta_ref, logq = self._kl_reference_samples()
        # IW: current emu vs previous on-disk model (natural pair for this version).
        logp_prev = self._log_iw_emu_for_version(emu_version, theta_ref=theta_ref, logq=logq)

        prev_chain = None
        kl_all = kl_sel = NAN
        if use_chains:
            # Baseline: compare with the last tempered chain, untempered by
            # importance weights.
            reference = self.hpd_chain if self.hpd_chain is not None and len(self.hpd_chain) >= 2 else None
            curr_chain, kl_all, kl_sel = self._convergence_chain(
                emu_version, reference,
                None if reference is None else reference.untempered_log_weights(),
            )
            if reference is None:
                logger.warning(f"No usable tempered stash for baseline chain KL on {_version_tag(emu_version)}")
            else:
                logger.info(f"Baseline chain Jeffreys KL ({_version_tag(emu_version)} vs last tempered): all={kl_all:.4g}, sel={kl_sel:.4g}")
            prev_chain = curr_chain

        self._append_rose_convergence_row(emu_version, initial_dchi2, kl_all, kl_sel, False, 0)

        attempt = 0
        converged = False
        reason = "max_retrain"
        dchi2 = initial_dchi2
        mad_history = [float(initial_dchi2.get("mad_r", NAN))]
        kl_sel_history = []

        while attempt < max_retrain:
            attempt += 1
            # Draw new training points from the last tempered chain
            self.chain = self.hpd_chain
            t0 = time.perf_counter()
            n_extra = self._add_training_points(settings.kl_extra_size)
            time_training_set_s = time.perf_counter() - t0
            emu_version += 1
            logger.info(
                f"Convergence retrain {attempt}/{max_retrain}: added {n_extra} training points ({_version_tag(emu_version)})",
            )
            t1 = time.perf_counter()
            self.emulators.train(self.training_set, emu_version, self.iterations + 1)
            time_train_emulator_s = time.perf_counter() - t1
            self._append_timing_row(self.max_iterations, time_training_set_s,
                                    time_train_emulator_s, 0.0)

            self.convergence_results["accuracy"] = self._test_emulator_accuracy(emu_version)
            dchi2 = self._test_delta_chi2(emu_version)
            self.convergence_results["delta_chi2"] = dchi2
            mad_history.append(float(dchi2.get("mad_r", NAN)))

            # Passive IW KL (all + selected) -> rose_kl.txt
            if theta_ref is not None and logp_prev is not None:
                logp_curr = self.emulated.log_posteriors(theta_ref)
                kl_iw_all, kl_iw_sel, ess = self._iw_kl(theta_ref, logp_prev, logq, logp_curr)
                self._append_rose_kl_row(emu_version, "iw_emu", kl_iw_all, NAN,
                                         kl_iw_sel, NAN, ess, 1.0)
                logp_prev = logp_curr
                logger.info(
                    f"Passive IW KL after {_version_tag(emu_version)}: all={kl_iw_all:.4g}, sel={kl_iw_sel:.4g} (ESS~{ess:.0f})",
                )
            elif theta_ref is not None:
                # Fallback if baseline IW failed (e.g. missing previous model).
                logp_prev = self.emulated.log_posteriors(theta_ref)

            kl_all = kl_sel = NAN
            chain_kl_pass = False
            if use_chains:
                reference = prev_chain if prev_chain is not None and len(prev_chain) > 1 else None
                # Consecutive untempered chains are compared unweighted
                curr_chain, kl_all, kl_sel = self._convergence_chain(emu_version, reference, None)
                if reference is not None and len(curr_chain) > 1:
                    chain_kl_pass = bool(np.isfinite(kl_sel) and kl_sel < threshold)
                    kl_sel_history.append(kl_sel)
                    logger.info(
                        f"Chain Jeffreys KL ({_version_tag(emu_version)} vs previous): all={kl_all:.4g}, sel={kl_sel:.4g} "
                        f"(threshold {threshold:.4g}, pass={chain_kl_pass})",
                    )
                prev_chain = curr_chain

            self._append_rose_convergence_row(emu_version, dchi2, kl_all, kl_sel,
                                              chain_kl_pass, n_extra)
            if dchi2.get("mad_pass", False):
                converged, reason = True, "mad_pass"
                break
            if use_chains and chain_kl_pass:
                converged, reason = True, "chain_kl_pass"
                break

        if converged:
            logger.info(f"Final-stage convergence reached ({reason}) after {attempt} retrain(s).")
        else:
            logger.warning(
                f"Final-stage convergence NOT reached after {attempt} retrain(s) "
                f"(last MAD={dchi2.get('mad_r', NAN):.4g}, last kl_sel={kl_sel:.4g}). Proceeding with last emulator.",
            )

        self.kl_converged = bool(converged)
        results = {
            "converged": bool(converged),
            "reason": reason,
            "n_retrain": int(attempt),
            "mad_history": np.array(mad_history, dtype=float),
            "kl_sel_history": np.array(kl_sel_history, dtype=float),
            "threshold": threshold,
            "mad_threshold": float(settings.delta_chi2_mad_threshold),
        }
        return results, use_chains

    def _convergence_chain(self, emu_version: int, reference: Optional[Chain],
                           reference_logw: Optional[np.ndarray]) -> Tuple[Chain, float, float]:
        """Run an untempered final-sampler chain on the current emulator and
        compare it with ``reference``, weighted by ``reference_logw``.

        The chain is kept as ``_from_emumodel_{version}``. Returns the chain
        and the Gaussian Jeffreys KL for all and the selected parameters.
        """
        logger.info(f"Running untempered {self.settings.final_sampler} chain on {_version_tag(emu_version)}")
        t_samp = self._run_sampler(self.final_sampler, 1.0,
                                   label=f"_from_emumodel_{int(emu_version)}")
        self._append_timing_row(self.max_iterations, 0.0, 0.0, t_samp)
        chain = self.chain
        kl_all = kl_knn_all = kl_sel = kl_knn_sel = NAN
        if reference is not None and len(chain) > 1:
            logw_ref = reference_logw
            kl_all, kl_knn_all, _ = self._chain_kl(reference.theta, chain.theta, logw_ref,
                                                   self._kl_all_param_indices())
            kl_sel, kl_knn_sel, _ = self._chain_kl(reference.theta, chain.theta, logw_ref,
                                                   self._kl_selected_param_indices())
        self._append_rose_kl_row(emu_version, "untempered_chain", kl_all, kl_knn_all,
                                 kl_sel, kl_knn_sel, float(len(chain)), 1.0)
        return chain, kl_all, kl_sel

    def _chain_kl(self, chain_a, chain_b, logw_a, param_indices):
        s = self.settings.convergence
        return kl.chain_kl(chain_a, chain_b, param_indices, logw_a=logw_a,
                           n_samples=s.kl_n_samples, k=s.kl_knn_k, debias=s.kl_knn_debias)

    def _log_iw_emu_for_version(self, emu_version: int, theta_ref: Optional[np.ndarray] = None,
                                logq: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """Log passive IW KL of ``emumodel_{v}`` vs ``emumodel_{v-1}``.

        Returns the current emulator's log-posterior on ``theta_ref`` (for
        chaining into the next IW comparison), or ``None`` if unavailable.
        """
        if theta_ref is None or logq is None:
            theta_ref, logq = self._kl_reference_samples()
        if theta_ref is None or logq is None:
            logger.warning(f"No tempered reference samples; skipping IW KL for {_version_tag(emu_version)}")
            return None

        logp_curr = self.emulated.log_posteriors(theta_ref)
        prev_version = int(emu_version) - 1
        if prev_version < 1:
            logger.info(f"No previous emulator before {_version_tag(emu_version)}; skipping IW KL")
            return logp_curr

        logp_prev = self._log_posteriors_at_version(theta_ref, prev_version)
        if logp_prev is None:
            logger.warning(f"Skipping IW KL for {_version_tag(emu_version)} (could not evaluate previous emulator)")
            return logp_curr

        kl_iw_all, kl_iw_sel, ess = self._iw_kl(theta_ref, logp_prev, logq, logp_curr)
        self._append_rose_kl_row(int(emu_version), "iw_emu", kl_iw_all, NAN,
                                 kl_iw_sel, NAN, ess, 1.0)
        # Recorded for the end-of-run summary
        self.last_emulator_kl = {"version": int(emu_version), "kl": float(kl_iw_sel), "ess": ess}
        logger.info(
            f"Passive IW KL for {_version_tag(emu_version)} vs {_version_tag(prev_version)}: all={kl_iw_all:.4g}, sel={kl_iw_sel:.4g} (ESS~{ess:.0f})",
        )
        return logp_curr

    def _iw_kl(self, theta, logp_a, logq, logp_b) -> Tuple[float, float, float]:
        """Importance-weighted Gaussian KL for all and the selected parameters,
        and the smaller effective sample size."""
        kl_all, ess_all = kl.importance_gaussian_kl(
            theta[:, self._kl_all_param_indices()], logp_a, logq, logp_b)
        kl_sel, ess_sel = kl.importance_gaussian_kl(
            theta[:, self._kl_selected_param_indices()], logp_a, logq, logp_b)
        return kl_all, kl_sel, float(min(ess_all, ess_sel))

    def _log_posteriors_at_version(self, theta: np.ndarray, emu_version: int) -> Optional[np.ndarray]:
        """Emulated log posteriors under a previously saved emulator."""
        path = self.emulators.model_dir(emu_version)
        if not os.path.isdir(path):
            logger.warning(f"Cannot evaluate log-posterior for {path}: directory not found")
            return None
        try:
            with self.emulators.version_loaded(emu_version):
                return self.emulated.log_posteriors(theta)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(f"Failed to load/evaluate {path} for IW KL: {exc}")
            return None

    def _kl_reference_samples(self):
        """A subsample of the last tempered chain, and its (tempered) log density,
        as the proposal for importance-weighted KL estimates."""
        chain = self.hpd_chain
        if chain is None or len(chain) < 2:
            return None, None
        n = len(chain)
        logq = chain.tempering * np.asarray(chain.logpost, dtype=float)
        idx = np.random.choice(n, size=min(int(self.settings.convergence.kl_n_samples), n),
                               replace=False)
        return np.asarray(chain.theta, dtype=float)[idx], logq[idx]

    # ------------------------------------------------------------------
    # Per-iteration KL divergence between consecutive chains
    # ------------------------------------------------------------------
    def record_iteration_kl(self) -> None:
        """Compute and save the KL divergence between this round's chain and
        the previous round's, after untempering both.

        Reports Gaussian and k-NN Jeffreys KL for all parameters and for the
        selected ``kl_params`` subspace. Appends one row to ``rose_kl.txt``.
        """
        chain = self.chain
        if chain is None or len(chain) < 2:
            logger.warning("No usable MCMC chain available; skipping per-iteration KL divergence.")
            return
        theta = np.asarray(chain.theta, dtype=float)
        logw = chain.untempered_log_weights()
        kl_gauss_all, kl_knn_all, ess = self._kl_vs_previous(
            theta, logw, self._kl_all_param_indices(), "all")
        kl_gauss_sel, kl_knn_sel, _ = self._kl_vs_previous(
            theta, logw, self._kl_selected_param_indices(), "sel")
        self._append_rose_kl_row(self.iterations + 1, "tempered_chain", kl_gauss_all,
                                 kl_knn_all, kl_gauss_sel, kl_knn_sel, ess, chain.tempering)
        logger.info(
            f"Iteration {self.iterations + 1} chain-to-chain KL (untempered): "
            f"all Gaussian={kl_gauss_all:.4g} kNN={kl_knn_all:.4g}; sel Gaussian={kl_gauss_sel:.4g} kNN={kl_knn_sel:.4g}; "
            f"ESS={ess:.0f}, T={chain.tempering:.4g}",
        )

    def _kl_vs_previous(self, theta: np.ndarray, logw: np.ndarray, param_indices,
                        key: str) -> Tuple[float, float, float]:
        """Gaussian + kNN KL between this chain and the previous round's, on
        one parameter subspace, then remember this chain's summary for the next."""
        s = self.settings.convergence
        sub = theta[:, np.asarray(param_indices, dtype=int)]
        moments = kl.weighted_moments(sub, logw)
        if moments is None:
            return NAN, NAN, NAN
        mean, cov, ess = moments
        samples = kl.resample_equal_weight(sub, logw, cov, min(int(s.kl_n_samples), len(sub)))

        kl_gauss = kl_knn = NAN
        previous = self.kl_previous.get(key)
        if previous is not None:
            mean_prev, cov_prev = previous["moments"]
            if mean_prev.shape == mean.shape:
                kl_gauss = kl.symmetric_gaussian_kl(mean_prev, cov_prev, mean, cov)
            if previous["samples"].shape[1] == samples.shape[1]:
                kl_knn = kl.knn_kl_symmetric(previous["samples"], samples,
                                             k=s.kl_knn_k, debias=s.kl_knn_debias)
        self.kl_previous[key] = {"moments": (mean, cov), "samples": samples}
        return float(kl_gauss), float(kl_knn), float(ess)

    def _append_rose_kl_row(self, iteration: int, source: str, kl_gauss_all: float,
                            kl_knn_all: float, kl_gauss_sel: float, kl_knn_sel: float,
                            ess: float, tempering: float) -> None:
        _append_row(
            os.path.join(self.save_dir, "rose_kl.txt"),
            "iteration\tsource\tkl_gaussian_all\tkl_knn_all\t"
            "kl_gaussian_sel\tkl_knn_sel\tess\ttempering\n",
            f"{iteration}\t{source}\t{kl_gauss_all:.6e}\t{kl_knn_all:.6e}\t"
            f"{kl_gauss_sel:.6e}\t{kl_knn_sel:.6e}\t"
            f"{ess:.1f}\t{tempering:.6g}\n",
        )

    def _kl_all_param_indices(self) -> np.ndarray:
        return np.arange(self.ndim, dtype=int)

    def _kl_selected_param_indices(self) -> np.ndarray:
        return np.asarray(self.settings.convergence.kl_param_indices, dtype=int)

    # ------------------------------------------------------------------
    # Saving / plotting helpers
    # ------------------------------------------------------------------
    def _save_convergence_results(self) -> None:
        """Persist convergence diagnostics to an npz file."""
        save_dict: Dict[str, Any] = {}
        for name, res in self.convergence_results.get("accuracy", {}).items():
            for key in ("modes", "percentile_levels", "percentiles", "median_rel_error",
                        "max_rel_error", "cov_percentiles", "median_rel_cov_error",
                        "max_rel_cov_error"):
                save_dict[f"accuracy/{name}/{key}"] = res[key]

        dchi2 = self.convergence_results.get("delta_chi2", {})
        for key in (
            "delta_chi2", "chi2_true", "chi2_emu",
            "mean", "std", "median", "abs_median", "abs_max", "n_valid",
            "mad_r", "std_r", "frac_abs_r_lt_2", "max_abs_r",
            "mad_threshold", "max_abs_r_threshold", "mad_pass",
        ):
            if key in dchi2:
                save_dict[f"delta_chi2/{key}"] = dchi2[key]

        kl_results = self.convergence_results.get("kl", {})
        for key in ("converged", "reason", "n_retrain", "threshold", "mad_threshold",
                    "mad_history", "kl_sel_history"):
            if key in kl_results:
                save_dict[f"kl/{key}"] = kl_results[key]

        out_path = os.path.join(self.convergence_dir, "convergence_tests.npz")
        np.savez(out_path, **save_dict)
        logger.info(f"Saved convergence diagnostics to {out_path}")

    def _plot_accuracy(self, name: str, result: Dict[str, Any], tag: str, cov: bool) -> None:
        """Save a figure of the accuracy percentiles, relative to the data
        vector (``cov = False``) or to its standard deviations (``cov = True``)."""
        plt = _get_pyplot()
        if plt is None:
            return
        modes = result["modes"]
        percentiles = result["cov_percentiles" if cov else "percentiles"]
        fig = plt.figure(figsize=(6, 5))
        plt.fill_between(modes, 0, percentiles[2], color="salmon", label="99%", alpha=0.8)
        plt.fill_between(modes, 0, percentiles[1], color="red", label="95%", alpha=0.7)
        plt.fill_between(modes, 0, percentiles[0], color="darkred", label="68%", alpha=1.0)
        if cov:
            plt.axhline(y=1.0, color="grey", linestyle="--", label=r"$1\sigma$")
            plt.ylabel(r"$\frac{|\mathrm{emu} - \mathrm{test}|}{\sqrt{\mathrm{diag}(C)}}$",
                       fontsize=24)
            plt.title(f"Emulator accuracy (cov-normalized): {name} ({tag})", fontsize=14)
            out_path = os.path.join(self.convergence_dir, f"accuracy_cov_{name}_{tag}.png")
        else:
            plt.axhline(y=0.01, color="grey", linestyle="--")
            plt.ylabel(r"$\frac{|\mathrm{emu} - \mathrm{test}|}{\mathrm{test}}$", fontsize=24)
            plt.title(f"Emulator accuracy: {name} ({tag})", fontsize=14)
            out_path = os.path.join(self.convergence_dir, f"accuracy_{name}_{tag}.png")
        plt.legend(frameon=False, fontsize=16, loc="upper left")
        plt.xlabel("modes", fontsize=16)
        plt.tight_layout()
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved accuracy figure to {out_path}")

    def _plot_delta_chi2(self, result: Dict[str, Any], tag: str) -> None:
        """Save a histogram of the per-test-point Delta chi^2."""
        plt = _get_pyplot()
        if plt is None:
            return
        delta = result["delta_chi2"]
        delta = delta[np.isfinite(delta)]
        if delta.size == 0:
            return
        fig = plt.figure(figsize=(6, 5))
        plt.hist(delta, bins=min(50, max(10, delta.size // 5)), color="steelblue", alpha=0.85)
        plt.axvline(0.0, color="k", linestyle="--", linewidth=1)
        plt.xlabel(r"$\Delta \chi^2 = \chi^2_{\mathrm{emu}} - \chi^2_{\mathrm{true}}$", fontsize=16)
        plt.ylabel("count", fontsize=16)
        plt.title(
            rf"{tag}: MAD(r)={result.get('mad_r', NAN):.2g}, "
            rf"max$|r|$={result.get('max_abs_r', NAN):.2g}, "
            rf"med$\Delta\chi^2$={result['median']:.2g}",
            fontsize=13,
        )
        plt.tight_layout()
        out_path = os.path.join(self.convergence_dir, f"delta_chi2_{tag}.png")
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved Delta chi^2 figure to {out_path}")


def _version_tag(emu_version: int) -> str:
    return f"emumodel_{int(emu_version)}"


def _append_row(path: str, header: str, row: str) -> None:
    """Append a row to a tab-separated file, writing the header if it is new."""
    write_header = not os.path.isfile(path)
    with open(path, "a") as f:
        if write_header:
            f.write(header)
        f.write(row)


def _get_pyplot():
    """Return a headless-safe pyplot module, or ``None`` if unavailable."""
    try:
        import matplotlib
        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
        return plt
    except Exception as exc:  # pragma: no cover - matplotlib optional
        logger.warning(f"matplotlib unavailable ({exc}); skipping convergence plots.")
        return None
