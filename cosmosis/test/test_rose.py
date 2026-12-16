"""Fast end-to-end tests of the ROSE sampler.

They use a two-parameter Gaussian likelihood (rose_test_module.py) and tiny
networks, training sets and chains, so each run takes a few seconds. The
checks are about the machinery: files, chains, resuming, reloading a trained
emulator, and partial emulation. The emulator is still accurate enough that
the posterior comes out roughly right.
"""
import os

import numpy as np
import pytest

from cosmosis import Inifile, LikelihoodPipeline, Sampler, TextColumnOutput

pytest.importorskip("jax")
pytest.importorskip("optax")
pytest.importorskip("emcee")

TEST_DIR = os.path.split(os.path.abspath(__file__))[0]

# Small but still accurate: Δχ² errors on held-out points are well below 1.
FAST_OPTIONS = {
    "seed": "1234",
    "iterations": "2",
    "initial_size": "60",
    "resample_size": "30",
    "final_test_size": "20",
    "emcee_walkers": "8",
    "emcee_samples": "100",
    "n_hidden": "16 16",
    "n_cycles_per_training": "2",
    "max_epochs": "300 300",
    "patience_values": "30 30",
    "batch_sizes": "16",
    "data_transformation": "norm",
}


def make_sampler(tmp_path, partial=False, **options):
    """Build a configured ROSE sampler writing to tmp_path/chain.txt."""
    values = tmp_path / "values.ini"
    values.write_text("[parameters]\np1 = -1.0 0.0 1.0\np2 = -1.0 0.0 1.0\n")
    override = {
        ("runtime", "root"): TEST_DIR,
        ("runtime", "verbosity"): "quiet",
        ("pipeline", "modules"): "like",
        ("pipeline", "values"): str(values),
        ("pipeline", "quiet"): "T",
        ("like", "file"): "rose_test_module.py",
    }
    if partial:
        override[("pipeline", "modules")] = "theory like"
        override[("theory", "file")] = "rose_test_theory.py"
        override[("like", "from_block")] = "T"
        override[("rose", "last_emulated_module")] = "theory"
        override[("rose", "keys")] = "rose_theory.y"
        override[("rose", "fixed_keys")] = "rose_theory.x"
    for key, value in {**FAST_OPTIONS, **options}.items():
        override[("rose", key)] = str(value)

    ini = Inifile(None, override=override)
    pipeline = LikelihoodPipeline(ini)
    resume = str(options.get("resume", "F")) == "T"
    output = TextColumnOutput(str(tmp_path / "chain.txt"), resume=resume)
    # Network weights and emcee draw from NumPy's global random state
    np.random.seed(1)
    sampler = Sampler.registry["rose"](ini, pipeline, output)
    sampler.config()
    return sampler, output


def run_to_end(sampler, output):
    while not sampler.is_converged():
        sampler.execute()
    output.close()


def load_chain(path):
    with open(path) as f:
        header = f.readline()[1:].split()
    return dict(zip(header, np.loadtxt(path, ndmin=2).T))


def test_rose_full_pipeline(tmp_path):
    sampler, output = make_sampler(tmp_path)
    run_to_end(sampler, output)

    save_dir = tmp_path / "chain.rose_output"
    for name in ["emumodel_1", "emumodel_2", "rose_summary.txt", "rose_kl.txt",
                 "rose_timing.txt", "total_training_set.npz",
                 "total_testing_set.npz", "rose_checkpoint.pkl"]:
        assert (save_dir / name).exists(), name
    # The first round's tempered chain is kept next to the final one
    assert (tmp_path / "chain_tempering_0.05_iteration_1.txt").exists()

    chain = load_chain(tmp_path / "chain.txt")
    assert len(chain["post"]) > 100
    assert np.allclose(chain["tempered_post"], chain["post"])
    # The data were made with p1 = 0.3, p2 = -0.2
    for name, truth in [("parameters--p1", 0.3), ("parameters--p2", -0.2)]:
        assert abs(chain[name].mean() - truth) < 2 * chain[name].std()

    # The emulator matches the pipeline on the held-out points
    dchi2 = sampler.convergence_results["delta_chi2"]
    assert dchi2["mad_pass"]
    assert dchi2["n_valid"] == 20


def test_rose_resume(tmp_path):
    # Stop after the first round, as if the job had been killed
    sampler, output = make_sampler(tmp_path)
    sampler.execute()
    output.close()
    assert not sampler.is_converged()

    sampler, output = make_sampler(tmp_path, resume="T")
    assert sampler.iterations == 1
    run_to_end(sampler, output)
    assert (tmp_path / "chain.rose_output" / "emumodel_2").exists()
    assert (tmp_path / "chain_tempering_0.05_iteration_1.txt").exists()
    assert len(load_chain(tmp_path / "chain.txt")["post"]) > 100


def test_rose_pretrained_and_partial(tmp_path):
    # Partial emulation: emulate the theory module, run the likelihood normally
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    sampler, output = make_sampler(train_dir, partial=True)
    run_to_end(sampler, output)
    model = train_dir / "chain.rose_output" / "emumodel_2"
    assert (model / "y.npz").exists()

    # Reuse the trained emulator without any training
    reuse_dir = tmp_path / "reuse"
    reuse_dir.mkdir()
    sampler, output = make_sampler(
        reuse_dir, partial=True, trained_before="T", load_emu_filename=str(model)
    )
    run_to_end(sampler, output)
    assert not (reuse_dir / "chain.rose_output" / "emumodel_1").exists()
    chain = load_chain(reuse_dir / "chain.txt")
    assert len(chain["post"]) > 100
    assert abs(chain["parameters--p1"].mean() - 0.3) < 2 * chain["parameters--p1"].std()
