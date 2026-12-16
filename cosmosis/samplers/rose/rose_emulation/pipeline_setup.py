"""
The emulated pipeline: the CosmoSIS pipeline in which emulators replace the
slow modules.

There are two ways to build it:

* Whole-pipeline emulation (the default). ROSE finds the module that wrote
  each ``data_vector/NAME_theory`` value, and the emulated pipeline is an
  :class:`EmulatorModule` followed by copies of those likelihood modules,
  patched to read the emulated theory vector instead of computing it.
* Partial emulation (``last_emulated_module`` with ``keys``). The emulated
  pipeline is an :class:`EmulatorModule` writing ``keys``, followed by the
  modules after ``last_emulated_module``, unchanged.

Either way, an optional ``prior_module`` is run first.
"""

import logging
import copy
import types
from typing import Any, Dict, List, Optional

import numpy as np

from ....runtime import LikelihoodPipeline
from .emulator_module import EmulatorModule
from .evaluation import evaluate_fiducial
from .settings import EmulationSettings

logger = logging.getLogger(__name__)


class EmulatedPipeline:
    """The emulated pipeline, and what the full one gave at the fiducial point.

    Attributes:
        likelihood_names: The emulated quantities, one emulator each, in order
        sizes: The length of each emulated quantity
        data, inv_cov: Data vector and inverse covariance of each likelihood
            that has them (whole-pipeline emulation only)
        fiducial_errors: Standard deviation of each element of each quantity
        vector_metadata: Per-likelihood bin and angle labels of each element,
            used by the 3x2pt options and to remap reloaded emulators
        fixed_vector: The ``fixed_keys`` values at the fiducial point
        pipeline: The emulated LikelihoodPipeline
        module: Its EmulatorModule
    """

    def __init__(self, pipeline: Any, settings: EmulationSettings, chi2_cut_off: float):
        logger.info("Computing fiducial data vector and setting up emulated pipeline")
        self.full_pipeline = pipeline
        self.settings = settings

        fiducial = evaluate_fiducial(
            pipeline, settings.keys, settings.error_keys, pipeline.start_vector()
        )
        if not fiducial.theory:
            raise ValueError(
                "ROSE found no theory vectors to emulate: no module in the "
                "pipeline wrote a data_vector/NAME_theory value. Likelihood "
                "modules built on GaussianLikelihood only write it if their "
                "likelihood_only option is F (the default), so check that "
                "likelihood_only is not set to T. Otherwise, set "
                "last_emulated_module and keys to say what to emulate."
            )
        block = fiducial.block
        self.likelihood_names: List[str] = list(fiducial.theory.keys())
        self.sizes: Dict[str, int] = {n: int(len(v)) for n, v in fiducial.theory.items()}
        self.data = fiducial.data
        self.inv_cov = fiducial.inv_cov
        self.fiducial_errors = {n: np.asarray(v) for n, v in fiducial.errors.items()}
        self.vector_metadata = _extract_vector_metadata(block)
        logger.info(
            f"Fiducial data vectors per likelihood: "
            f"{[(n, self.sizes[n]) for n in self.likelihood_names]} "
            f"(total size={sum(self.sizes.values())})"
        )

        fixed_inputs = {(sec, key): block[sec, key] for (sec, key) in settings.fixed_keys}
        logger.info(f"Fixed inputs: {list(fixed_inputs.keys())}")
        self.fixed_vector = _fixed_vector(block, settings.fixed_keys)
        _log_fiducial_chi2(block, chi2_cut_off)

        self.module = EmulatorModule.as_module("emulator")
        modules = self._emulated_modules(block)
        logger.info(f"Emulated modules: {[m.name for m in modules]}")

        logger.info("Creating emulated pipeline")
        self.pipeline = LikelihoodPipeline(
            pipeline.options, modules=modules, values=pipeline.values_file
        )
        self.module.data.set_emulator_info({
            "fixed_inputs": fixed_inputs,
            "pipeline": pipeline,
            "outputs": settings.keys,
            "sizes": self.sizes,
            "likelihood_names": self.likelihood_names,
            "output_indices": {name: None for name in self.likelihood_names},
        })
        logger.info("Emulated pipeline setup complete")

    def _emulated_modules(self, block: Any) -> list:
        full_modules = self.full_pipeline.modules
        module_names = [m.name for m in full_modules]
        logger.info(f"Pipeline modules: {module_names}")

        last = self.settings.last_emulated_module
        if last:
            if last not in module_names:
                raise ValueError(f"Module '{last}' not found in pipeline")
            # Partial emulation: the emulator, then the rest of the pipeline
            modules = [self.module, *full_modules[module_names.index(last) + 1:]]
        else:
            # Whole-pipeline emulation: the emulator supplies the theory
            # vector each likelihood module would compute, so run patched
            # copies of the likelihood modules after it.
            patched = []
            for module, like_name in self._find_likelihood_modules(block):
                m_copy = copy.copy(module)
                _read_theory_from_emulator(m_copy, like_name)
                patched.append(m_copy)
            modules = [self.module, *patched]

        prior_module = self.settings.prior_module
        if prior_module:
            if prior_module not in module_names:
                raise ValueError(f"Module '{prior_module}' not found in pipeline")
            modules.insert(0, full_modules[module_names.index(prior_module)])
        else:
            logger.warning("No prior module found")
        return modules

    def _find_likelihood_modules(self, block: Any) -> list:
        """Find the module that computed each likelihood in the fiducial run.

        Uses the block's access log to see which module wrote each
        ``data_vector/{name}_theory`` value.

        Returns:
            List of (module, likelihood_name) pairs, in pipeline order.
        """
        writer = {}
        current_module = None
        for i in range(block.get_log_count()):
            action, section, name, _ = block.get_log_entry(i)
            if action == "MODULE-START":
                current_module = section
            elif (
                action in ("WRITE-OK", "REPLACE-OK")
                and section.lower() == "data_vector"
                and name.lower().endswith("_theory")
            ):
                writer[name.lower()[: -len("_theory")]] = current_module

        names_by_module = {}
        for like_name in self.likelihood_names:
            module_name = writer.get(like_name.lower())
            if module_name is None:
                raise ValueError(
                    f"Could not find which pipeline module computed likelihood "
                    f"'{like_name}', so ROSE cannot emulate the full pipeline. "
                    "Set last_emulated_module and keys instead."
                )
            names_by_module.setdefault(module_name, []).append(like_name)

        pairs = []
        for module in self.full_pipeline.modules:
            names = names_by_module.get(module.name)
            if not names:
                continue
            if len(names) > 1:
                raise ValueError(
                    f"Module '{module.name}' computes several likelihoods "
                    f"({names}); ROSE full-pipeline emulation needs one "
                    "likelihood per module."
                )
            pairs.append((module, names[0]))
        return pairs

    def install(self, emulators: Dict[str, Any],
                output_indices: Optional[Dict[str, Optional[np.ndarray]]] = None) -> None:
        """Make the pipeline use ``emulators``, and optionally remap their outputs."""
        self.module.data.set_emulator(emulators)
        if output_indices is not None:
            self.module.data.output_indices = output_indices

    def run(self, p: np.ndarray) -> Any:
        """Run the emulated pipeline at physical parameters ``p``."""
        return self.pipeline.run_results(p)

    def log_posteriors(self, theta: np.ndarray) -> np.ndarray:
        """Emulated (untempered) log posterior at each row of ``theta``."""
        logp = np.full(len(theta), -np.inf)
        for i, p in enumerate(theta):
            try:
                logp[i] = self.run(p).post
            except Exception:  # pragma: no cover - defensive
                pass
        return logp


def _read_theory_from_emulator(module: Any, like_name: str) -> None:
    """Make a likelihood module read its theory vector from the emulator.

    The module's ``extract_theory_points`` is replaced so that it returns
    ``data_vector/{like_name}_theory_emulated``, which :class:`EmulatorModule`
    writes. This only works for likelihoods built as classes with an
    ``extract_theory_points`` method, such as ``GaussianLikelihood``
    subclasses.
    """
    original_setup = module.setup_function
    key = f"{like_name}_theory_emulated"

    def setup_wrapper(config):
        instance = original_setup(config)
        if not hasattr(instance, "extract_theory_points"):
            raise ValueError(
                f"ROSE cannot emulate the full pipeline for module "
                f"'{module.name}': it has no extract_theory_points method. "
                "Set last_emulated_module and keys instead."
            )

        def emulated_extract_theory_points(self, block):
            return block["data_vector", key]

        instance.extract_theory_points = types.MethodType(emulated_extract_theory_points, instance)
        return instance

    module.setup_function = setup_wrapper


def _extract_vector_metadata(block: Any) -> Dict[str, Dict[str, Any]]:
    """Per-likelihood labels of each element of the data_vector theory values.

    The metadata is keyed by likelihood name, matching the emulated
    quantities in whole-pipeline emulation.
    """
    metadata: Dict[str, Dict[str, Any]] = {}
    for sec, key in block.keys(section="data_vector"):
        if not key.endswith("_theory"):
            continue
        base_key = key[:-7]
        item = {
            "base_key": base_key,
            "size": int(np.asarray(block[sec, key]).size),
        }
        if all(block.has_value(sec, base_key + suffix) for suffix in ("_angle", "_bin1", "_bin2")):
            item["angle"] = np.asarray(block[sec, base_key + "_angle"]).astype(float)
            item["bin1"] = np.asarray(block[sec, base_key + "_bin1"]).astype(int)
            item["bin2"] = np.asarray(block[sec, base_key + "_bin2"]).astype(int)

        # Per-element spectrum name (shear_cl / galaxy_shear_cl / galaxy_cl).
        # Needed for block-wise amplitude_prefactor; absent or placeholder on
        # CosmoSIS <= 3.19.
        name_key = base_key + "_name"
        if block.has_value(sec, name_key):
            name_arr = np.asarray(block[sec, name_key])
            if name_arr.dtype.kind in ("U", "S", "O") and name_arr.size == item["size"]:
                item["name"] = name_arr.astype(str)
            elif name_arr.size == item["size"]:
                item["name"] = name_arr
            else:
                logger.warning(
                    f"data_vector/{name_key} has unexpected shape {getattr(name_arr, 'shape', None)} (expected {item['size']}); "
                    "not storing spectrum names.",
                )
        metadata[base_key] = item
    return metadata


def _fixed_vector(block: Any, fixed_keys) -> np.ndarray:
    """The ``fixed_keys`` values, flattened into one vector."""
    values = []
    for sec, key in fixed_keys:
        value = block[sec, key]
        if isinstance(value, (int, float)):
            values.append(value)
        else:
            values.extend(np.asarray(value).flatten())
    return np.array(values) if values else np.array([])


def _log_fiducial_chi2(block: Any, chi2_cut_off: float) -> None:
    for sec, key in block.keys(section="data_vector"):
        if key.endswith("_chi2"):
            logger.info(f"Fiducial chi2: {block[sec, key]:.2f}, cutoff: {chi2_cut_off}")
            return
    logger.warning("No chi2 value found in fiducial evaluation")
