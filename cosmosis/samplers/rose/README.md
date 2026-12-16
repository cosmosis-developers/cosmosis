# ROSE Sampler Documentation

**ROSE** (Rapid Online Sampling Emulator) is an emulator-accelerated MCMC sampler for CosmoSIS that uses neural networks to speed up cosmological parameter estimation by 10–1000×.

## Quick start

Set `sampler = rose` in the `[runtime]` section of your parameter file. Most runs need no `[rose]` options; `preset = fast` gives a quick look and `preset = careful` a more thorough run.

All options are listed and explained in `sampler.yaml`, which generates the sampler's page in the CosmoSIS documentation.

## What's in this directory

- `README.md` - This file
- `sampler.yaml` - Description and options, used for the documentation
- `rose_sampler.py` - Main sampler implementation
- `rose_emulation/` - Everything else used by the sampler:
  - `settings.py` - Reads, checks and holds the options (frozen dataclasses), including presets
  - `data.py` - `PointSet` (full-pipeline evaluations) and `Chain` (a sampler's output)
  - `evaluation.py` - Running the full pipeline at training and test points
  - `training_points.py` - Choosing training and test points, outlier pruning, saving datasets
  - `pipeline_setup.py` - `EmulatedPipeline`: the pipeline with the emulator in place of the slow modules
  - `emulators.py` - `EmulatorSet`: training, saving and loading the emulators
  - `nn_emulator.py` - Neural network emulator (the plain MLP)
  - `sampling.py` - The emcee and nautilus samplers on the emulated pipeline
  - `nuts.py` - The NUTS sampler (NumPyro), using the emulators' JAX gradients
  - `chain_output.py` - Writing chains to the output file, and keeping earlier ones
  - `convergence.py` - Emulator accuracy, Δχ², and Kullback-Leibler divergence (KL) diagnostics
  - `kl.py` - KL divergence estimators
  - `checkpoint.py` - Checkpoints for resuming a run
  - `summary.py` - The end-of-run summary
  - `emulator_module.py` - Emulator module interface
  - `utils.py` - Functions run on pool workers, and small helpers
  - `three_by_two/` - Optional extras for tomographic 3x2pt data vectors, only loaded when used:
    - `networks.py` - The `nn_model = EmbMLP`, `SharedTrunkMLP` and `SharedTrunkEmbMLP` networks
    - `shared_trunk.py` - Probe partition and parameter routing for the shared-trunk networks
    - `bin_embedding.py` - Tomographic bin-pair embedding layout for `EmbMLP` / `SharedTrunkEmbMLP`
    - `amplitude_prefactor.py` - `amplitude_prefactor = T`
    - `pca_per_bin.py` - `data_transformation = PCA_per_bin`
    - `spectrum_emulator.py` - `spectrum_emulators = T`
    - `vector_blocks.py` - Splitting a 3x2pt data vector into probes and bin pairs
