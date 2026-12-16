"""
The summary printed at the end of a ROSE run.

It collects the checks that tell a user whether to trust the result, says
PASS or WARN for each, and suggests what to change when one warns. The same
text is written to ``rose_summary.txt`` in the save directory.
"""

import logging
import math
import os
from typing import Any, List, Tuple

logger = logging.getLogger(__name__)

PASS = "PASS"
WARN = "WARN"
NOT_RUN = "not run"


def _emulator_accuracy_check(sampler: Any) -> Tuple[str, List[str]]:
    """Held-out Δχ² test of the final emulator."""
    results = getattr(sampler, "convergence_results", None) or {}
    dchi2 = results.get("delta_chi2")
    if not dchi2 or "mad_r" not in dchi2:
        if sampler.settings.emulation.trained_before:
            why = "a pre-trained emulator was loaded"
        else:
            why = "there were no held-out test points (final_test_size = 0)"
        return NOT_RUN, [f"Not run because {why}."]

    threshold = float(sampler.settings.convergence.delta_chi2_mad_threshold)
    lines = [
        f"On {dchi2.get('n_valid', '?')} held-out full-pipeline points, the "
        f"chi^2 errors have median {dchi2['median']:.3g} and median "
        f"absolute deviation {dchi2['mad_r']:.3g} (threshold {threshold:.3g}).",
    ]
    if dchi2.get("mad_pass"):
        return PASS, lines
    lines.append(
        "The emulator is not accurate enough near the posterior peak. Try "
        "preset = careful or kl_convergence = T to retrain automatically, "
        "or increase resample_size or iterations."
    )
    return WARN, lines


def _emulator_stability_check(sampler: Any) -> Tuple[str, List[str]]:
    """KL divergence between the posteriors of the last two emulators."""
    record = getattr(sampler, "last_emulator_kl", None)
    if not record or not math.isfinite(record["kl"]):
        return NOT_RUN, ["Not run: there was no earlier emulator to compare with."]
    threshold = float(sampler.settings.convergence.kl_threshold)
    lines = [
        f"The KL divergence between the posteriors of the last two emulators "
        f"is {record['kl']:.3g} (threshold {threshold:.3g}).",
    ]
    if record["kl"] < threshold:
        return PASS, lines
    lines.append(
        "The posterior was still changing when training stopped. Increase "
        "iterations or resample_size, or use preset = careful."
    )
    return WARN, lines


def _nuts_chain_check(record: dict) -> Tuple[str, List[str]]:
    """Whether the final NUTS chains mixed, from R-hat and divergences."""
    if not record:
        return NOT_RUN, ["Not run: no final NUTS chain was recorded."]
    summary = (
        f"Largest R-hat {record['max_r_hat']:.3f}, smallest effective sample "
        f"size {record['min_n_eff']:.0f}, {record['n_divergent']} divergent "
        f"transitions in {record['n_samples']} samples."
    )
    problems = []
    if not record["max_r_hat"] < 1.01:
        problems.append(
            "R-hat above 1.01 means the chains disagree: increase "
            "nuts_num_warmup and nuts_num_samples."
        )
    if record["n_divergent"] > 0:
        problems.append(
            "Divergent transitions mean NUTS could not follow the posterior "
            "everywhere: try a higher nuts_target_accept_prob."
        )
    if problems:
        return WARN, [summary] + problems
    return PASS, [summary]


def _final_chain_check(sampler: Any) -> Tuple[str, List[str]]:
    """Whether the final chain converged (emcee or NUTS)."""
    final_sampler = sampler.settings.final_sampler
    chain = sampler.chain
    record = chain.diagnostics if chain is not None and chain.sampler == final_sampler else None
    if final_sampler == "nuts":
        return _nuts_chain_check(record)
    if final_sampler != "emcee":
        return NOT_RUN, [
            f"Not checked here for final_sampler = {final_sampler}; "
            "see that sampler's own output."
        ]
    if not record or record["tempering"] != 1.0:
        return NOT_RUN, ["Not run: no final emcee chain was recorded."]
    if record["converged"]:
        return PASS, [
            f"emcee converged after {record['n_steps']} steps per walker "
            f"(autocorrelation time {record['tau_max']:.3g})."
        ]
    lines = [
        f"emcee stopped at the limit of {record['n_steps']} steps per walker "
        "before the autocorrelation time had settled."
    ]
    if math.isfinite(record["tau_max"]):
        lines[0] += (
            f" With an autocorrelation time of {record['tau_max']:.3g} it needs "
            f"about {int(50 * record['tau_max'])} steps."
        )
    lines.append("Increase emcee_samples.")
    return WARN, lines


def run_summary_lines(sampler: Any) -> List[str]:
    """The end-of-run summary, as lines of text."""
    checks = [
        ("Emulator accuracy", _emulator_accuracy_check(sampler)),
        ("Emulator stability", _emulator_stability_check(sampler)),
        ("Final chain", _final_chain_check(sampler)),
    ]
    statuses = [status for _, (status, _) in checks]
    overall = WARN if WARN in statuses else PASS

    lines = ["", "=" * 60, f" ROSE summary: {overall}", "=" * 60]
    for title, (status, details) in checks:
        lines.append(f"{title}: {status}")
        lines.extend("    " + line for line in details)
    if sampler.settings.output.save_output:
        lines.append(f"Models, diagnostics and plots are in {sampler.save_dir}")
    lines.append("=" * 60)
    return lines


def write_run_summary(sampler: Any) -> None:
    """Print the end-of-run summary and save it to rose_summary.txt."""
    lines = run_summary_lines(sampler)
    text = "\n".join(lines) + "\n"
    print(text)
    if sampler.settings.output.save_output:
        path = os.path.join(sampler.save_dir, "rose_summary.txt")
        with open(path, "w") as f:
            f.write(text)
        logger.info(f"Summary saved to {path}")
