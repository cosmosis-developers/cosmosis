"""
Training, saving and loading ROSE's emulators.

One independent emulator is trained per likelihood (per emulated quantity),
so each can be configured separately. A set of them is saved per training
as ``{save_dir}/emumodel_{version}/{likelihood}.npz``; the version goes up
by one with each training, normally once per round.
"""

import logging
import contextlib
import os
from timeit import default_timer
from typing import Any, Dict, List, Optional

import numpy as np

from .data import PointSet
from .pipeline_setup import EmulatedPipeline
from .settings import EmulationSettings, NetworkSettings
from .utils import mkdir, parse_bool_flag

logger = logging.getLogger(__name__)

# The emulator a process holds before it has loaded any
_NOTHING_LOADED = object()


class EmulatorSet:
    """The current emulators of an :class:`EmulatedPipeline`.

    Attributes:
        emulators: The emulator of each likelihood
        output_indices: For reloaded emulators trained with a different
            data vector layout, which of their outputs to use (or None)
        version: The ``emumodel_{version}`` most recently trained here
        loaded_path: The model directory last trained or loaded, used to tell
            whether a pool worker needs to reload (see utils.get_sampler)
    """

    def __init__(self, emulated: EmulatedPipeline, network: NetworkSettings,
                 emulation: EmulationSettings, save_dir: str):
        self.emulated = emulated
        self.network = network
        self.emulation = emulation
        self.save_dir = save_dir
        self.param_names = [str(p) for p in emulated.full_pipeline.varied_params]
        self.emulators: Dict[str, Any] = {}
        self.output_indices: Dict[str, Optional[np.ndarray]] = {
            name: None for name in emulated.likelihood_names
        }
        self.version = 0
        self.loaded_path: Any = _NOTHING_LOADED

    def model_dir(self, version: int) -> str:
        return os.path.join(self.save_dir, f"emumodel_{int(version)}")

    def worker_path(self) -> Optional[str]:
        """Which emulator pool workers should load to match this process.

        The latest trained model directory, or None for a pre-trained run,
        where workers load ``load_emu_filename`` themselves.
        """
        if self.emulation.trained_before:
            return None
        return self.model_dir(self.version)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, training_set: PointSet, version: int, round_number: int) -> None:
        """Train one emulator per likelihood, saved as ``emumodel_{version}``.

        Args:
            training_set: The full-pipeline evaluations to train on
            version: The model version; normally the round number, but the
                final-round convergence loop retrains with later versions
            round_number: The current round, counting from 1
        """
        self.version = version
        n_samp, n_in = training_set.unit.shape
        logger.info(f"Model parameters: {self.param_names}")
        logger.info(f"emumodel_{version}: training on {n_samp} points")

        iter_dir = self.model_dir(version)
        mkdir(iter_dir)
        X = {param: training_set.theta[:, i] for i, param in enumerate(self.param_names)}
        # Batch sizes are given for the first training; later ones, on a
        # larger training set, are scaled (see _training_kwargs)
        first_training = len(training_set.points_per_iteration) == 1
        initial_n = int(training_set.points_per_iteration[0])

        trained: Dict[str, Any] = {}
        start_time = default_timer()
        for name in self.emulated.likelihood_names:
            y = training_set.data_vectors[name]
            if parse_bool_flag(self.network.get("spectrum_emulators", name), "spectrum_emulators"):
                trained[name] = self._train_spectrum_emulators(
                    name, X, y, n_samp, iter_dir, first_training, initial_n, round_number
                )
                continue
            logger.info(
                f"Training emulator for '{name}': {n_in} params -> {y.shape[1]} outputs "
                f"using {n_samp} training points"
            )
            model_filename = os.path.join(iter_dir, name)
            emu = self._build_nn_emulator(
                name=name,
                model_parameters=self.param_names,
                n_out=y.shape[1],
                datavector=self.emulated.data.get(name),
                inv_cov=self.emulated.inv_cov.get(name),
                metadata=self.emulated.vector_metadata.get(name),
                round_number=round_number,
            )
            emu.train(X, y, **self._training_kwargs(
                name, model_filename, n_samp, first_training, initial_n
            ))
            self._save_vector_metadata(model_filename, name)
            trained[name] = emu

        logger.info(
            f"Trained {len(trained)} likelihood emulator(s) in "
            f"{default_timer() - start_time:.1f} seconds"
        )
        self.emulators = trained
        self.emulated.install(trained)
        self.loaded_path = iter_dir

    def _training_kwargs(self, name: str, model_filename: str, n_samp: int,
                         first_training: bool, initial_n: int) -> Dict[str, Any]:
        """Keyword arguments for NNEmulator.train for one likelihood."""
        network = self.network
        n_cycles = network.get("n_cycles_per_training", name)
        batch_sizes = list(network.get("batch_sizes", name))
        if len(batch_sizes) == 1:
            batch_sizes = batch_sizes * n_cycles
        elif len(batch_sizes) != n_cycles:
            raise ValueError(
                f"batch_sizes for likelihood '{name}' has length "
                f"{len(batch_sizes)} but n_cycles_per_training is "
                f"{n_cycles} (use a single value to broadcast)"
            )
        val_split = float(network.get("validation_split", name))
        if not first_training:
            # After the first round the batches are a fixed fraction of the
            # training set, whatever the configured batch_sizes (as
            # sampler.yaml says)
            batch_sizes = [max(1, int((1. - val_split) * n_samp / 5)) for b in batch_sizes]
            logger.info(
                f"Scaled batch_sizes for '{name}' "
                f"(n_train={n_samp}, initial={initial_n}): {batch_sizes}"
            )
        kwargs: Dict[str, Any] = {
            "model_filename": model_filename,
            "n_cycles_per_training": n_cycles,
            "batch_sizes": batch_sizes,
            "test_split": network.get("validation_split", name),
            "n_hidden": list(network.get("n_hidden", name)),
        }
        for option in ("learning_rates", "gradient_accumulation_steps",
                       "patience_values", "max_epochs"):
            values = network.get_optional(option, name)
            if values is None:
                continue
            values = list(values)
            if len(values) != n_cycles:
                raise ValueError(
                    f"{option} for likelihood '{name}' has length "
                    f"{len(values)} but n_cycles_per_training is {n_cycles}"
                )
            kwargs[option] = values
        return kwargs

    def _build_nn_emulator(self, *, name: str, model_parameters: List[str], n_out: int,
                           datavector: Optional[np.ndarray], inv_cov: Optional[np.ndarray],
                           metadata: Optional[Dict[str, Any]], round_number: int,
                           spectra: Optional[Any] = None):
        """Construct and configure an :class:`NNEmulator` for training."""
        from .nn_emulator import NNEmulator

        network = self.network
        if spectra is None:
            spectra = network.get("amplitude_prefactor_spectra", name)
        nn_model = str(network.get("nn_model", name))
        if nn_model in ("EmbMLP", "SharedTrunkMLP", "SharedTrunkEmbMLP") and not metadata:
            raise ValueError(
                f"nn_model={nn_model} for '{name}' requires fiducial vector metadata "
                "(name/bin1/bin2, or angle+bin1+bin2 for name inference)."
            )
        head_n_hidden = network.get_optional("head_n_hidden", name)
        transformation = network.get("data_transformation", name)
        emu = NNEmulator(
            model_parameters,
            np.arange(n_out),
            nn_model,
            network.get("loss_function", name),
            round_number,
            transformation,
            network.get("n_pca", name),
            datavector,
            inv_cov,
            amplitude_prefactor=network.get("amplitude_prefactor", name),
            embedding_dim=network.get("embedding_dim", name),
            head_n_hidden=list(head_n_hidden) if head_n_hidden else None,
            trunk_skip_connection=network.trunk_skip_connection,
            trunk_params=network.trunk_params,
        )
        emu.configure_amplitude_prefactor(metadata, spectra=spectra)
        if str(transformation) == "PCA_per_bin":
            emu.configure_bin_pair_pca(metadata, spectra=spectra)
        return emu

    def _train_spectrum_emulators(self, name: str, X: Dict[str, np.ndarray], y: np.ndarray,
                                  n_samp: int, iter_dir: str, first_training: bool,
                                  initial_n: int, round_number: int):
        """Train one NNEmulator per spectrum and wrap them as a composite."""
        from .three_by_two.spectrum_emulator import CompositeSpectrumEmulator
        from .three_by_two.vector_blocks import (
            slice_vector_metadata,
            spectrum_mode_indices,
            spectrum_model_parameters,
        )

        metadata = self.emulated.vector_metadata.get(name)
        if not metadata:
            raise ValueError(
                f"spectrum_emulators=T for '{name}' requires fiducial vector "
                "metadata (name/bin1/bin2 or angle+bin1+bin2)."
            )
        spectra = self.network.get("amplitude_prefactor_spectra", name)
        mode_indices = spectrum_mode_indices(metadata, spectra=spectra)
        spectrum_order = list(mode_indices.keys())
        if not spectrum_order:
            raise ValueError(
                f"spectrum_emulators=T for '{name}' found no spectrum slices "
                "in vector metadata."
            )
        n_out = int(y.shape[1])
        logger.info(
            f"Training spectrum emulators for '{name}': {n_out} modes -> "
            f"{spectrum_order} ({n_samp} training points)"
        )

        data_full = self.emulated.data.get(name)
        inv_full = self.emulated.inv_cov.get(name)
        emulators = {}
        for spectrum, idx in mode_indices.items():
            params_s = spectrum_model_parameters(spectrum, self.param_names)
            if not params_s:
                raise ValueError(
                    f"[{name}/{spectrum}] spectrum_model_parameters removed all "
                    "varied parameters; check exclusion lists."
                )
            X_s = {p: X[p] for p in params_s}
            y_s = y[:, idx]
            meta_s = slice_vector_metadata(metadata, idx, spectrum=spectrum)
            data_s = None if data_full is None else np.asarray(data_full).ravel()[idx]
            inv_s = None
            if inv_full is not None:
                inv_s = np.atleast_2d(np.asarray(inv_full, dtype=float))[np.ix_(idx, idx)]
            dropped = [p for p in self.param_names if p not in params_s]
            logger.info(
                f"  [{name}/{spectrum}] {len(params_s)}/{len(self.param_names)} "
                f"params -> {y_s.shape[1]} modes"
                + (f" (dropped {dropped})" if dropped else "")
            )
            model_filename = os.path.join(iter_dir, f"{name}__{spectrum}")
            # Pass only this spectrum name so amp/PCA name inference matches the
            # sliced vector (full data_sets list would expect 3 blocks).
            emu = self._build_nn_emulator(
                name=name,
                model_parameters=params_s,
                n_out=int(y_s.shape[1]),
                datavector=data_s,
                inv_cov=inv_s,
                metadata=meta_s,
                round_number=round_number,
                spectra=spectrum,
            )
            emu.ignore_extra_params = True
            emu.train(X_s, y_s, **self._training_kwargs(
                name, model_filename, n_samp, first_training, initial_n
            ))
            emulators[spectrum] = emu

        composite = CompositeSpectrumEmulator(
            emulators=emulators,
            mode_indices=mode_indices,
            n_modes=n_out,
            spectrum_order=spectrum_order,
            likelihood_name=name,
        )
        composite.trained = True
        model_filename = os.path.join(iter_dir, name)
        composite.save_to(model_filename)
        # Persist sliced metadata onto each spectrum file (after save_to, which
        # rewrites the npz) and full metadata onto the composite manifest.
        for spectrum, idx in mode_indices.items():
            info_file = os.path.join(iter_dir, f"{name}__{spectrum}") + ".npz"
            _add_to_npz(info_file, {
                "rose_vector_metadata": np.array(
                    [slice_vector_metadata(metadata, idx, spectrum=spectrum)], dtype=object
                ),
                "rose_likelihood_name": np.array(name),
                "rose_spectrum_name": np.array(spectrum),
            })
        self._save_vector_metadata(model_filename, name)
        return composite

    def _save_vector_metadata(self, model_filename: str, likelihood_name: str) -> None:
        """Store the likelihood's fiducial vector metadata in its model file,
        so a reloaded emulator can be remapped to a new data vector layout."""
        item = self.emulated.vector_metadata.get(likelihood_name)
        if item is None:
            return
        _add_to_npz(model_filename + ".npz", {
            "rose_vector_metadata": np.array([item], dtype=object),
            "rose_likelihood_name": np.array(likelihood_name),
        })

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load(self, path: Optional[str] = None) -> None:
        """Load one saved emulator per likelihood.

        Args:
            path: A model directory, as written by :meth:`train`, containing
                ``{likelihood_name}.npz`` files. If None, use
                ``load_emu_filename``, which may instead give a path per
                likelihood.
        """
        from .nn_emulator import NNEmulator
        from .three_by_two.spectrum_emulator import CompositeSpectrumEmulator

        load_setting = self.emulation.load_emu_filename
        per_likelihood = path is None and isinstance(load_setting, dict)
        if path is not None:
            load_dir = path
        elif per_likelihood:
            load_dir = None
        elif load_setting:
            load_dir = load_setting
        else:
            raise ValueError("No emulator to load: load_emu_filename is not set")

        if per_likelihood:
            logger.info("Loading pre-trained emulators from per-likelihood paths")
        else:
            if not os.path.isdir(load_dir):
                raise FileNotFoundError(
                    f"Emulator directory not found: {load_dir}. Expected one .npz "
                    f"per likelihood."
                )
            logger.info(f"Loading pre-trained emulators from {load_dir}")

        loaded: Dict[str, Any] = {}
        output_indices: Dict[str, Optional[np.ndarray]] = {}
        for name in self.emulated.likelihood_names:
            base_path = _emulator_base_path(name, load_setting, load_dir)
            info_file = base_path + ".npz"
            if not os.path.exists(info_file):
                raise FileNotFoundError(
                    f"Emulator info file for likelihood '{name}' not found: {info_file}"
                )

            default_trafo = self.network.get("data_transformation", name)
            if CompositeSpectrumEmulator.is_manifest(info_file):
                emu = CompositeSpectrumEmulator.load(
                    base_path, default_data_transformation=str(default_trafo)
                )
                with np.load(info_file, allow_pickle=True) as data:
                    output_size = int(np.asarray(data["n_modes"]).item())
                    trained_item = _saved_metadata(data)
                for spectrum, sub in emu.emulators.items():
                    self._restore_amplitude_prefactor(name, sub, None)
                    sub.ignore_extra_params = True
                logger.info(
                    f"[{name}] Loaded composite spectrum emulators: "
                    f"{list(emu.spectrum_order)} (n_modes={output_size})"
                )
            else:
                with np.load(info_file, allow_pickle=True) as data:
                    data_transformation_init = default_trafo
                    if "data_transformation" in data:
                        dt = data["data_transformation"]
                        if hasattr(dt, "item"):
                            dt = dt.item()
                        if isinstance(dt, dict) and "data_transformation" in dt:
                            data_transformation_init = str(dt["data_transformation"])
                    if "parameters" in data:
                        model_parameters = list(data["parameters"])
                    else:
                        model_parameters = list(self.param_names)
                        logger.warning(
                            f"[{name}] Could not find parameters in info file, "
                            "using pipeline parameters"
                        )
                    if "modes" not in data:
                        raise ValueError(
                            f"[{name}] Could not determine output size from info file. "
                            "Please ensure 'modes' is present, or retrain the emulator."
                        )
                    output_size = len(data["modes"])
                    trained_item = _saved_metadata(data)

                emu = NNEmulator(
                    model_parameters,
                    np.ones(output_size),
                    data_transformation=data_transformation_init,
                )
                emu.load(base_path)
                self._restore_amplitude_prefactor(name, emu, trained_item)
                self._check_parameters(name, emu, model_parameters)

            loaded[name] = emu
            output_indices[name] = self._output_indices(name, output_size, trained_item)
            logger.info(
                f"[{name}] Pre-trained emulator loaded successfully "
                f"(output size {output_size})"
            )

        self.emulators = loaded
        self.output_indices = output_indices
        self.emulated.install(loaded, output_indices)

    def _check_parameters(self, name: str, emu: Any, model_parameters: List[str]) -> None:
        """Let a loaded emulator ignore extra pipeline parameters, if allowed."""
        ignore_extra = self.emulation.ignore_missing_emu_params
        emu.ignore_extra_params = ignore_extra
        if not ignore_extra:
            return
        trained_params = set(model_parameters)
        extra = [p for p in self.param_names if p not in trained_params]
        missing = [p for p in trained_params if p not in self.param_names]
        if extra:
            logger.info(
                f"[{name}] Ignoring pipeline parameter(s) not seen during "
                f"training: {extra}"
            )
        if missing:
            logger.warning(
                f"[{name}] Emulator expects parameter(s) not varied by the "
                f"current pipeline: {missing}. Predictions may be invalid."
            )

    def _output_indices(self, name: str, output_size: int,
                        trained_item: Optional[Dict[str, Any]]) -> Optional[np.ndarray]:
        """Map a loaded emulator's outputs onto the current data vector, if
        its size differs (e.g. trained with different scale cuts)."""
        expected_size = int(self.emulated.sizes[name])
        if output_size == expected_size:
            return None
        if trained_item is None:
            raise ValueError(
                f"[{name}] Loaded emulator output size ({output_size}) does not "
                f"match current data vector size ({expected_size}) and no metadata "
                "is available for remapping. Please retrain with metadata support."
            )
        mapped = _remap_indices(trained_item, self.emulated.vector_metadata.get(name))
        if mapped is None or mapped.size != expected_size:
            raise ValueError(
                f"[{name}] Loaded emulator output size does not match current data "
                "vector size and automatic remapping from metadata failed. "
                "Please retrain with the current scale cuts."
            )
        logger.info(
            f"[{name}] Applying output index remapping for loaded emulator "
            f"(trained size={output_size}, current size={expected_size})"
        )
        return mapped

    def _restore_amplitude_prefactor(self, name: str, emu: Any,
                                     trained_item: Optional[Dict[str, Any]]) -> None:
        """Rebuild / validate amplitude_prefactor after loading an NNEmulator."""
        ini_amp = parse_bool_flag(
            self.network.get("amplitude_prefactor", name), "amplitude_prefactor"
        )
        if emu.amplitude_prefactor_enabled and emu.amplitude_prefactor is None:
            md = trained_item or self.emulated.vector_metadata.get(name)
            if md is None and getattr(emu, "vector_metadata", None) is not None:
                md = emu.vector_metadata
            if md is None:
                raise ValueError(
                    f"[{name}] Loaded emulator has amplitude_prefactor_enabled=T "
                    "but no amplitude_prefactor_state and no rose_vector_metadata "
                    "to rebuild it. Retrain with amplitude_prefactor=T."
                )
            emu.amplitude_prefactor_enabled = True
            emu.configure_amplitude_prefactor(
                md, spectra=self.network.get("amplitude_prefactor_spectra", name)
            )
        if ini_amp and emu.amplitude_prefactor is None:
            raise ValueError(
                f"[{name}] amplitude_prefactor=T in the ini, but the loaded "
                "emulator was trained without amplitude_prefactor. The prefactor "
                "cannot be applied after the fact (weights learned the unscaled "
                "vector). Load an emulator trained with amplitude_prefactor=T, "
                "or retrain."
            )
        if (not ini_amp) and emu.amplitude_prefactor is not None:
            logger.warning(
                f"[{name}] amplitude_prefactor=F in the ini, but the loaded emulator "
                "was trained with amplitude_prefactor=T. Keeping the saved "
                "prefactor (required for correct predictions). The ini flag "
                "only affects training, not trained_before loads.",
            )
        if emu.amplitude_prefactor is not None:
            logger.info(
                f"[{name}] Loaded emulator uses amplitude_prefactor ({emu.amplitude_prefactor.amp_family}): "
                f"WL={int(emu.amplitude_prefactor.wl_mask.sum()):d} XC={int(emu.amplitude_prefactor.xc_mask.sum()):d} GC={int(emu.amplitude_prefactor.gc_mask.sum()):d}",
            )

    @contextlib.contextmanager
    def version_loaded(self, version: int):
        """Temporarily use the saved ``emumodel_{version}``, restoring the
        current emulators afterwards."""
        saved = (self.emulators, self.output_indices, self.loaded_path)
        try:
            self.load(self.model_dir(version))
            yield
        finally:
            self.emulators, self.output_indices, self.loaded_path = saved
            self.emulated.install(self.emulators, self.output_indices)


def _add_to_npz(info_file: str, entries: Dict[str, Any]) -> None:
    """Add entries to an existing npz file, if it exists."""
    if not os.path.exists(info_file):
        return
    with np.load(info_file, allow_pickle=True) as data:
        save_dict = {key: data[key] for key in data.files}
    save_dict.update(entries)
    np.savez_compressed(info_file, **save_dict)


def _saved_metadata(data: Any) -> Optional[Dict[str, Any]]:
    """The fiducial vector metadata saved with an emulator, if any."""
    if "rose_vector_metadata" in data.files:
        md = list(data["rose_vector_metadata"])
        if md:
            return md[0]
    return None


def _emulator_base_path(name: str, load_setting: Any, load_dir: Optional[str]) -> str:
    """The emulator base path (without ``.npz``) for a likelihood.

    ``load_setting`` is either a single directory/base path (in which case
    ``load_dir`` is used and the file is ``{load_dir}/{name}.npz``) or a
    per-likelihood dict mapping likelihood name to a path. A per-likelihood
    value may be given as a directory (``{dir}/{name}.npz``), a base path
    (``{base}.npz``), or the full ``.npz`` file itself.
    """
    if not isinstance(load_setting, dict) or load_dir is not None:
        return os.path.join(load_dir, name)

    if name in load_setting:
        val = load_setting[name]
    elif "__default__" in load_setting:
        val = os.path.join(load_setting["__default__"], name)
    else:
        raise FileNotFoundError(
            f"No emulator path specified for likelihood '{name}' in "
            "load_emu_filename. Provide a 'name:path' token per likelihood "
            "or a 'default:dir' fallback."
        )
    if val.endswith(".npz"):
        return val[:-4]
    if os.path.isdir(val):
        return os.path.join(val, name)
    return val


def _tagged_row_keys(item: Dict[str, Any], n: int) -> list:
    """Row keys for (name?, bin1, bin2, angle) with ordinal disambiguation.

    The same (bin1, bin2, angle) triple can appear more than once per theory
    block (different probes). When spectrum ``name`` is available it is included
    in the key; otherwise occurrence order disambiguates duplicates.
    """
    bin1 = np.asarray(item["bin1"])
    bin2 = np.asarray(item["bin2"])
    angle = np.asarray(item["angle"])
    names = item.get("name")
    if names is not None:
        names = np.asarray(names).astype(str)
        if names.size != n:
            names = None
    counts: Dict[tuple, int] = {}
    keys = []
    for i in range(n):
        triple: tuple = (int(bin1[i]), int(bin2[i]), round(float(angle[i]), 12))
        if names is not None:
            triple = (str(names[i]),) + triple
        occ = counts.get(triple, 0)
        counts[triple] = occ + 1
        keys.append((triple, occ))
    return keys


def _remap_indices(trained_item: Dict[str, Any],
                   current_item: Optional[Dict[str, Any]]) -> Optional[np.ndarray]:
    """Which outputs of an emulator trained on ``trained_item``'s layout give
    the elements of the current layout, in order; None if they cannot be matched."""
    if not current_item:
        return None
    train_size = int(trained_item.get("size", 0))
    current_size = int(current_item.get("size", 0))
    tags = ("angle", "bin1", "bin2")
    if all(k in trained_item for k in tags) and all(k in current_item for k in tags):
        # Prefer spectrum-name keys when *both* sides have them; otherwise
        # fall back to (bin1, bin2, angle) so older emulators still remap.
        train_use = dict(trained_item)
        current_use = dict(current_item)
        if "name" not in trained_item or "name" not in current_item:
            train_use.pop("name", None)
            current_use.pop("name", None)
        train_keys = {key: i for i, key in enumerate(_tagged_row_keys(train_use, train_size))}
        indices = []
        for key in _tagged_row_keys(current_use, current_size):
            if key not in train_keys:
                return None
            indices.append(train_keys[key])
        return np.asarray(indices, dtype=int)
    if train_size != current_size:
        return None
    return np.arange(current_size, dtype=int)
