"""
Checkpointing so that an interrupted ROSE run can be resumed.

A checkpoint holds everything one round passes to the next: the training and
test sets, the previous tempered chain (used to place new training points),
the KL-diagnostic history, the emulator version counter and the NumPy random
state. Emulator models are not included; they are already saved in their
``emumodel_N`` directories.

ROSE writes a checkpoint at two points in each round:

* ``evaluated``: after the full-pipeline evaluations for the round, which are
  usually the expensive part. Resuming from here goes straight to training.
* ``complete``: at the end of the round, after sampling. This is not written
  for the final round. Resuming would otherwise have nothing left to do, but
  CosmoSIS starts a new output file when a run resumes, so the final chain
  would be lost. Instead the final round's training and sampling run again,
  without repeating any pipeline evaluations.
"""

import logging
import os
import pickle
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

CHECKPOINT_FILENAME = "rose_checkpoint.pkl"
CHECKPOINT_VERSION = 1
EVALUATED = "evaluated"
COMPLETE = "complete"

# Sampler attributes saved in a checkpoint. Missing ones are skipped.
CHECKPOINT_ATTRIBUTES = [
    # Training set
    "sample", "unit_sample", "sample_likes", "sample_priors", "sample_posts",
    "sample_data_vectors", "points_per_iteration", "initial_size_cut",
    "_pruned_training", "_batch_sizes_ref_n",
    # Held-out test set
    "sample_test", "unit_sample_test", "sample_data_vectors_test",
    "sample_likes_test", "sample_priors_test", "sample_posts_test",
    "points_per_iteration_test",
    # Latest tempered chain, used to choose the next training points
    "chain", "unit_chain", "chain_logpost", "chain_log_weights", "chain_tempering",
    # Previous-chain summaries for the chain-to-chain KL diagnostic
    "_kl_prev_chain_moments_all", "_kl_prev_chain_samples_all",
    "_kl_prev_chain_moments_sel", "_kl_prev_chain_samples_sel",
    # Emulator model counter
    "_current_emu_version",
]


def checkpoint_path(sampler: Any) -> str:
    return os.path.join(sampler.save_dir, CHECKPOINT_FILENAME)


def save_checkpoint(sampler: Any, stage: str) -> None:
    """Write a checkpoint for the current round at ``stage``."""
    state = {
        name: getattr(sampler, name)
        for name in CHECKPOINT_ATTRIBUTES
        if hasattr(sampler, name)
    }
    checkpoint = {
        "version": CHECKPOINT_VERSION,
        "stage": stage,
        "iterations": int(sampler.iterations),
        "max_iterations": int(sampler.max_iterations),
        "varied_params": [str(p) for p in sampler.pipeline.varied_params],
        "random_state": np.random.get_state(),
        "state": state,
    }
    path = checkpoint_path(sampler)
    # Write to a temporary file first so that an interruption cannot leave
    # a half-written checkpoint behind.
    tmp_path = path + ".tmp"
    with open(tmp_path, "wb") as f:
        pickle.dump(checkpoint, f)
    os.replace(tmp_path, path)
    logger.info(
        f"Saved checkpoint ({stage}, round {sampler.iterations + 1}) to {path}"
    )


def load_checkpoint(sampler: Any) -> bool:
    """Restore the sampler from its checkpoint, if there is one.

    Returns True if a checkpoint was loaded. On return,
    ``sampler._round_evaluated`` says whether the current round's pipeline
    evaluations are already done.
    """
    path = checkpoint_path(sampler)
    if not os.path.exists(path):
        logger.warning(f"resume = T but there is no checkpoint at {path}, "
                       "so starting from the beginning")
        return False

    with open(path, "rb") as f:
        checkpoint = pickle.load(f)

    if checkpoint.get("version") != CHECKPOINT_VERSION:
        raise ValueError(
            f"The checkpoint {path} was written by a different version of "
            "ROSE and cannot be resumed. Delete it to start again."
        )
    varied = [str(p) for p in sampler.pipeline.varied_params]
    if checkpoint["varied_params"] != varied:
        raise ValueError(
            f"The checkpoint {path} was made with different varied parameters "
            f"({checkpoint['varied_params']}), so it cannot be resumed. "
            "Delete it to start again."
        )
    if checkpoint["max_iterations"] != sampler.max_iterations:
        raise ValueError(
            f"The checkpoint {path} was made with iterations = "
            f"{checkpoint['max_iterations']}, not {sampler.max_iterations}. "
            "Use the same value to resume, or delete it to start again."
        )

    for name, value in checkpoint["state"].items():
        setattr(sampler, name, value)
    # Applied by restore_random_state once the resumed round starts, so that
    # set-up work done before then does not shift the random numbers.
    sampler._resume_random_state = checkpoint["random_state"]
    sampler.iterations = checkpoint["iterations"]
    sampler._round_evaluated = checkpoint["stage"] == EVALUATED

    if sampler._round_evaluated:
        where = "training the emulator"
    else:
        where = "drawing new training points"
    print(f"Resuming ROSE from its checkpoint: round {sampler.iterations + 1} "
          f"of {sampler.max_iterations}, starting with {where}.")
    return True


def restore_random_state(sampler: Any) -> None:
    """Restore NumPy's random state from the checkpoint, if resuming.

    Emulator training and the training-set draws use NumPy's global random
    state, so restoring it makes a resumed run match an uninterrupted one.
    """
    state = getattr(sampler, "_resume_random_state", None)
    if state is not None:
        np.random.set_state(state)
        sampler._resume_random_state = None
