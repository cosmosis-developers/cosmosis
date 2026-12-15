# ROSE Sampler Documentation

**ROSE** (Rapid Online Sampling Emulator) is an emulator-accelerated MCMC sampler for CosmoSIS that uses neural networks to speed up cosmological parameter estimation by 10–1000×.

## Quick Start

1. **Edit your pipeline ini file:**
   ```ini
   [runtime]
   sampler = rose
   ```

2. **Add ROSE options** (optional; defaults often suffice):
   ```ini
   [rose]
   # e.g. keys, last_emulated_module, n_training, etc.
   ```

3. **Run your analysis:**
   ```bash
   cosmosis your_pipeline.ini
   ```

## What's in this directory

- `README.md` - This file
- `rose_sampler.py` - Main sampler implementation
- `rose_emulation/` - Everything else used by the sampler:
  - `config.py` - Configuration handling
  - `pipeline_setup.py` - Pipeline setup and configuration
  - `emulator_management.py` - Emulator training and loading
  - `nn_emulator.py` - Neural network emulator (the plain MLP)
  - `data_processing.py` - Data processing and sample generation
  - `sampling.py` - MCMC sampling methods
  - `convergence.py` - Emulator accuracy, Δχ², and Kullback-Leibler divergence (KL) diagnostics
  - `emulator_module.py` - Emulator module interface
  - `utils.py` - Utility functions
  - `three_by_two/` - Optional extras for tomographic 3x2pt data vectors, only loaded when used:
    - `networks.py` - The `nn_model = EmbMLP`, `SharedTrunkMLP` and `SharedTrunkEmbMLP` networks
    - `shared_trunk.py` - Probe partition and parameter routing for the shared-trunk networks
    - `bin_embedding.py` - Tomographic bin-pair embedding layout for `EmbMLP` / `SharedTrunkEmbMLP`
    - `amplitude_prefactor.py` - `amplitude_prefactor = T`
    - `pca_per_bin.py` - `data_transformation = PCA_per_bin`
    - `spectrum_emulator.py` - `spectrum_emulators = T`
    - `vector_blocks.py` - Splitting a 3x2pt data vector into probes and bin pairs


## Need help?

1. **Check the module docstrings** in `rose_sampler.py` and the mixin modules for options and behaviour.
2. **Look at example pipelines** in the cosmosis-standard-library that use `sampler = rose`.
3. **Inspect diagnostic outputs** in your run directory.
4. **Post issues** with your configuration and error messages.

## Key features

- ⚡ **10-1000x speedup** for slow cosmological pipelines
- 🧠 **Neural network emulation** with iterative training
- 🔄 **Adaptive sampling** that improves the emulator over time
- 💾 **Reusable emulators** for parameter studies
- 📊 **Built-in diagnostics** to monitor emulator quality
- 🔧 **Full CosmoSIS integration** with all standard features
