"""
ROSE's options, read once from the ini file into frozen dataclasses.

Each group of options is a dataclass whose fields keep the ini option names,
so that ``settings.training.resample_size`` is the ``resample_size`` option.
The groups for the three samplers drop their prefix: ``settings.emcee.walkers``
is ``emcee_walkers``. All defaults and validation are here; the rest of ROSE
only reads the result of :func:`read_settings`.

Options described as per-likelihood (most of :class:`NetworkSettings`) hold
either a single value or a dict from likelihood name to value, with the key
``__default__`` for likelihoods not listed. Use :meth:`NetworkSettings.get` to
look one up.
"""

import logging
import tempfile
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar, Union

import numpy as np

from .utils import SAVE_NONE, SAVE_MODEL, SAVE_ALL, mkdir, parse_bool_flag

logger = logging.getLogger(__name__)

T = TypeVar("T")

# A value that can be set globally or per likelihood
PerLikelihood = Union[Any, Dict[str, Any]]


# ----------------------------------------------------------------------
# Parsing helpers
# ----------------------------------------------------------------------

def _parse_per_likelihood(
    raw: str,
    value_type: Callable[[str], Any] = str,
    default: Any = None,
) -> PerLikelihood:
    """Parse a setting that may be either global or per-likelihood.

    Accepted syntaxes (whitespace-separated tokens)::

        "log_norm"
            → "log_norm"  (single value applied to every likelihood)

        "lsst:signed_log_norm desi_bao:log_norm"
            → {"lsst": "signed_log_norm", "desi_bao": "log_norm"}

        "lsst:signed_log_norm default:log_norm"
            → {"lsst": "signed_log_norm", "__default__": "log_norm"}
            (``default:`` sets a fallback used by any likelihood not listed)

    Values are run through ``value_type`` (e.g. ``int``, ``float``) so numeric
    settings like ``n_pca`` or ``batch_sizes`` still type-check.
    """
    if raw is None or not str(raw).strip():
        return default
    tokens = str(raw).split()
    if len(tokens) == 1 and ":" not in tokens[0]:
        return value_type(tokens[0])
    result: Dict[str, Any] = {}
    for tok in tokens:
        if ":" not in tok:
            raise ValueError(
                f"Per-likelihood setting token '{tok}' is missing a ':'. "
                "Use either a single value (applied globally) or "
                "'name:value' pairs, e.g. 'lsst:log_norm desi_bao:norm'."
            )
        name, val = tok.split(":", 1)
        name = name.strip()
        key = "__default__" if name.lower() in ("default", "*") else name
        result[key] = value_type(val.strip())
    return result


def _parse_number_list(
    raw: str,
    value_type: Callable[[str], T] = float,
    default: Optional[List[T]] = None,
) -> Optional[List[T]]:
    """Parse a space- or comma-separated list of numbers from an ini string.

    Accepts forms like ``512 512 512``, ``512,512,512``, or ``[512, 512, 512]``.
    An empty / missing string returns ``default`` (typically ``None``, meaning
    the caller should fall back to its built-in schedule).
    """
    if raw is None or not str(raw).strip():
        return default
    cleaned = str(raw).strip().strip("[]()")
    cleaned = cleaned.replace(",", " ")
    parts = cleaned.split()
    if not parts:
        return default
    return [value_type(x) for x in parts]


def _parse_number_list_setting(
    raw: str,
    value_type: Callable[[str], T] = float,
    default: Any = None,
) -> Union[Optional[List[T]], Dict[str, List[T]]]:
    """Parse a number-list setting that may be global or per-likelihood.

    Global forms (applied to every likelihood)::

        "512 512 512"
        "512,512,512"
        "[512, 512, 512]"

    Per-likelihood forms use whitespace-separated ``name:v1,v2,...`` tokens
    (commas inside the value; avoid spaces inside a token)::

        "lsst:512,512,512 desi_bao:256,256,256,256"
        "lsst:1e-2,1e-3,1e-4 default:1e-2,1e-3,1e-4,1e-5"

    An empty / missing string returns ``default``.
    """
    if raw is None or not str(raw).strip():
        return default
    tokens = str(raw).split()
    if any(":" in tok for tok in tokens):
        result: Dict[str, List[T]] = {}
        for tok in tokens:
            if ":" not in tok:
                raise ValueError(
                    f"Per-likelihood list token '{tok}' is missing a ':'. "
                    "Use a global list (e.g. '512 512 512') or "
                    "'name:v1,v2,...' tokens (commas inside the value)."
                )
            name, val = tok.split(":", 1)
            name = name.strip()
            key = "__default__" if name.lower() in ("default", "*") else name
            parsed = _parse_number_list(val, value_type)
            if not parsed:
                raise ValueError(
                    f"Empty number list for likelihood '{name}' in setting "
                    f"token '{tok}'"
                )
            result[key] = parsed
        return result
    return _parse_number_list(raw, value_type, default=default)


def _parse_name_list(raw: str) -> List[str]:
    """Split a space- or comma-separated list of names."""
    return [p.strip() for p in str(raw).replace(",", " ").split() if p.strip()]


def _setting_values(setting: Any) -> list:
    """Return the list of concrete values inside a setting.

    Works for both scalars and per-likelihood dicts so validation code can
    iterate uniformly.
    """
    if isinstance(setting, dict):
        return list(setting.values())
    return [setting]


def for_likelihood(setting: PerLikelihood, likelihood_name: str, option: str = "") -> Any:
    """The value of a per-likelihood setting for one likelihood.

    Raises KeyError if the setting is a dict with neither this likelihood nor
    a ``__default__`` entry.
    """
    if isinstance(setting, dict):
        if likelihood_name in setting:
            return setting[likelihood_name]
        if "__default__" in setting:
            return setting["__default__"]
        raise KeyError(
            f"No value for setting '{option}' for likelihood '{likelihood_name}'"
        )
    return setting


def default_resample_hpd_fractions(n_resample: int) -> List[float]:
    """Default HPD fractions for each training resample step.

    ``n_resample = iterations - 1`` (initial LH is separate). Matches::

        4 iterations (3 resamples): 0.50, 0.60, 0.75
        5 iterations (4 resamples): 0.50, 0.60, 0.75, 0.90

    Otherwise linearly spaced from 0.50 → 0.90.
    """
    n = int(n_resample)
    if n <= 0:
        return []
    if n == 1:
        return [0.75]
    if n == 2:
        return [0.50, 0.75]
    if n == 3:
        return [0.50, 0.60, 0.75]
    if n == 4:
        return [0.50, 0.60, 0.75, 0.90]
    return [float(x) for x in np.linspace(0.50, 0.90, n)]


def resolve_param_indices(pipeline: Any, names: List[str]) -> List[int]:
    """Map ``section--name`` or unique ``name`` entries to varied-parameter indices."""
    if not names:
        return []
    varied = list(pipeline.varied_params)
    full = [str(p) for p in varied]
    short = [p.name for p in varied]
    indices: List[int] = []
    for raw in names:
        key = str(raw).strip()
        if key in full:
            indices.append(full.index(key))
            continue
        hits = [i for i, n in enumerate(short) if n == key]
        if len(hits) == 1:
            indices.append(hits[0])
            continue
        if len(hits) > 1:
            raise ValueError(
                f"Parameter '{key}' matches multiple varied "
                f"parameters {[full[i] for i in hits]}; use section--name"
            )
        raise ValueError(
            f"Parameter '{key}' not found in varied parameters {full}"
        )
    # Stable unique order
    seen = set()
    unique: List[int] = []
    for i in indices:
        if i not in seen:
            seen.add(i)
            unique.append(i)
    return unique


# ----------------------------------------------------------------------
# Presets and dependencies
# ----------------------------------------------------------------------

# Defaults changed by ``preset``. Options set explicitly in the ini file
# always win. Callables are evaluated with the number of varied parameters.
# ``standard`` is the plain defaults.
ROSE_PRESETS: Dict[str, Dict[str, Any]] = {
    # Quick look: smaller networks, fewer rounds and shorter training.
    "fast": {
        "iterations": 3,
        "initial_size": lambda ndim: max(500, 150 * ndim),
        "n_hidden": "128 128 128",
        "n_cycles_per_training": "3",
        "patience_values": "30 30 30",
        "max_epochs": "300 300 300",
    },
    "standard": {},
    # Publication runs: more rounds and training points, longer chains, and
    # the held-out-test convergence loop switched on.
    "careful": {
        "iterations": 5,
        "initial_size": lambda ndim: max(2000, 500 * ndim),
        "emcee_samples": 5000,
        "kl_convergence": True,
    },
}


# Python packages ROSE needs: import name -> pip package name
REQUIRED_PACKAGES = {
    "jax": "jax",
    "optax": "optax",
    "sklearn": "scikit-learn",
    "emcee": "emcee",
    "tqdm": "tqdm",
}
# Extra packages needed by each final_sampler choice
FINAL_SAMPLER_PACKAGES = {
    "emcee": {},
    "nautilus": {"nautilus": "nautilus-sampler"},
    "nuts": {"numpyro": "numpyro"},
}


def _missing_packages(packages: Dict[str, str]) -> List[str]:
    """pip names of the packages in ``packages`` that cannot be imported."""
    import importlib.util
    return [pip for name, pip in packages.items()
            if importlib.util.find_spec(name) is None]


def check_rose_dependencies() -> None:
    """Fail with one clear message if ROSE's required packages are missing."""
    missing = _missing_packages(REQUIRED_PACKAGES)
    if missing:
        raise ImportError(
            "The ROSE sampler needs these Python packages, which are not "
            f"installed: {', '.join(missing)}. Install them with "
            "pip install \"cosmosis[rose]\""
        )


def check_final_sampler_dependencies(final_sampler: str) -> None:
    """Fail with one clear message if final_sampler's packages are missing."""
    missing = _missing_packages(FINAL_SAMPLER_PACKAGES[final_sampler])
    if missing:
        raise ImportError(
            f"final_sampler = {final_sampler} needs these Python packages, "
            f"which are not installed: {', '.join(missing)}. Install them "
            f"with pip install {' '.join(missing)}"
        )


# ----------------------------------------------------------------------
# The settings
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class OutputSettings:
    """Where ROSE keeps its models, training sets and diagnostics."""
    save_dir: str
    # SAVE_NONE, SAVE_MODEL or SAVE_ALL
    save_output: int

    @property
    def save_all(self) -> bool:
        return self.save_output == SAVE_ALL


@dataclass(frozen=True)
class EmulationSettings:
    """What is emulated, and where pre-trained emulators come from."""
    # (section, name) pairs; empty keys means the whole pipeline is emulated
    keys: List[Tuple[str, str]]
    fixed_keys: List[Tuple[str, str]]
    error_keys: List[Tuple[str, str]]
    last_emulated_module: str
    prior_module: str
    trained_before: bool
    # A single path, or a per-likelihood dict of paths
    load_emu_filename: PerLikelihood
    ignore_missing_emu_params: bool


@dataclass(frozen=True)
class TrainingSettings:
    """The rounds of the run, and how training and test points are chosen."""
    iterations: int
    # One value per round; the last is always 1
    tempering: List[float]
    seed: Optional[int]
    initial_size: int
    resample_size: int
    chi2_cut_off: float
    final_test_size: int
    test_credible_fraction: float
    resample_hpd_nshells: int
    resample_hpd_radius_quantile: float
    # One value per resampling round (iterations - 1)
    resample_hpd_fractions: List[float]
    resample_weak_params: List[str]
    resample_weak_param_indices: List[int]
    remove_outliers: bool
    outlier_chi2_factor: float
    outlier_prune_n_early: int


@dataclass(frozen=True)
class NetworkSettings:
    """Network architecture, data transformation and training schedule.

    Most fields may be per-likelihood; use :meth:`get` to look one up.
    """
    nn_model: PerLikelihood
    n_hidden: PerLikelihood
    head_n_hidden: PerLikelihood
    trunk_skip_connection: bool
    trunk_params: Optional[List[str]]
    embedding_dim: PerLikelihood
    data_transformation: PerLikelihood
    n_pca: PerLikelihood
    loss_function: PerLikelihood
    amplitude_prefactor: PerLikelihood
    amplitude_prefactor_spectra: PerLikelihood
    spectrum_emulators: PerLikelihood
    n_cycles_per_training: PerLikelihood
    batch_sizes: PerLikelihood
    validation_split: PerLikelihood
    # The schedules below are None (or missing for a likelihood) to use the
    # defaults derived from n_cycles_per_training
    learning_rates: PerLikelihood
    gradient_accumulation_steps: PerLikelihood
    patience_values: PerLikelihood
    max_epochs: PerLikelihood

    def get(self, option: str, likelihood_name: str) -> Any:
        """The value of ``option`` for one likelihood."""
        return for_likelihood(getattr(self, option), likelihood_name, option)

    def get_optional(self, option: str, likelihood_name: str) -> Any:
        """Like :meth:`get`, but None if the option is unset for this likelihood.

        Used for optional schedule overrides (``learning_rates``,
        ``patience_values``, ...). A partial per-likelihood dict only overrides
        the listed likelihoods; others fall back to the built-in schedule.
        """
        value = getattr(self, option)
        if value is None:
            return None
        try:
            return for_likelihood(value, likelihood_name, option)
        except KeyError:
            return None


@dataclass(frozen=True)
class ConvergenceSettings:
    """The held-out emulator tests and KL diagnostics of the final round."""
    kl_convergence: bool
    kl_convergence_chain: bool
    kl_threshold: float
    kl_max_retrain: int
    kl_extra_size: int
    kl_n_samples: int
    delta_chi2_mad_threshold: float
    # <= 0 disables the cap
    delta_chi2_max_abs_r: float
    kl_knn_k: int
    kl_knn_debias: bool
    kl_exclude_params: List[str]
    kl_exclude_param_indices: List[int]
    kl_params: List[str]
    # The "selected" KL subspace: kl_params, or all minus kl_exclude_params
    kl_param_indices: List[int]


@dataclass(frozen=True)
class EmceeSettings:
    """emcee, used for every tempered round (and the final one by default)."""
    walkers: int
    samples: int
    burn: float
    thin: int


@dataclass(frozen=True)
class NautilusSettings:
    n_live: int
    n_update: int
    enlarge_per_dim: float
    n_points_min: int
    split_threshold: float
    n_networks: int
    n_batch: int
    f_live: float
    n_shell: int
    n_eff: float
    n_like_max: int
    discard_exploration: bool


@dataclass(frozen=True)
class NutsSettings:
    num_warmup: int
    num_samples: int
    num_chains: int
    target_accept_prob: float
    max_tree_depth: int
    step_size: float
    use_fixed_step_size: bool
    # none, diagonal or dense
    mass_matrix: str
    sample_unit_space: bool
    progress_bar: bool
    chain_method: str
    pilot_chain: str


@dataclass(frozen=True)
class RoseSettings:
    preset: str
    # emcee, nautilus or nuts
    final_sampler: str
    resume: bool
    output: OutputSettings
    emulation: EmulationSettings
    training: TrainingSettings
    network: NetworkSettings
    convergence: ConvergenceSettings
    emcee: EmceeSettings
    # Only set when final_sampler selects them
    nautilus: Optional[NautilusSettings]
    nuts: Optional[NutsSettings]


# ----------------------------------------------------------------------
# Reading the settings
# ----------------------------------------------------------------------

class _Reader:
    """Reads [rose] options, applying the preset's defaults."""

    def __init__(self, sampler: Any, preset_values: Dict[str, Any], ndim: int):
        self.sampler = sampler
        self.preset_values = preset_values
        self.ndim = ndim

    def __call__(self, option: str, option_type: type, default: Any) -> Any:
        return self.sampler.read_ini(option, option_type, default)

    def choices(self, option: str, option_type: type, choices: List[Any], default: Any) -> Any:
        return self.sampler.read_ini_choices(option, option_type, choices, default)

    def has(self, option: str) -> bool:
        return self.sampler.ini.has_option(self.sampler.name, option)

    def preset_default(self, option: str, fallback: Any) -> Any:
        """The default for ``option``: the preset's value if it sets one."""
        value = self.preset_values.get(option, fallback)
        return value(self.ndim) if callable(value) else value


def read_settings(sampler: Any) -> RoseSettings:
    """Read and validate all of ROSE's options.

    ``sampler`` is the RoseSampler, used for its ini-reading methods, its
    pipeline (to resolve parameter names) and its output (for the default
    save directory).
    """
    pipeline = sampler.pipeline
    ndim = len(pipeline.varied_params)
    preset = sampler.read_ini_choices("preset", str, list(ROSE_PRESETS), "standard")
    if ROSE_PRESETS[preset]:
        logger.info(f"Using the '{preset}' preset")
    read = _Reader(sampler, ROSE_PRESETS[preset], ndim)

    output = _read_output(read, sampler.output)
    emulation = _read_emulation(read)
    training = _read_training(read, pipeline)
    convergence = _read_convergence(read, pipeline, training)
    emcee = _read_emcee(read, training)
    network = _read_network(read, pipeline, emulation)

    final_sampler = read.choices(
        "final_sampler", str, ["emcee", "nautilus", "nuts", "numpyro"], "emcee"
    )
    # numpyro is an older name for nuts
    if final_sampler == "numpyro":
        final_sampler = "nuts"
    check_final_sampler_dependencies(final_sampler)
    nautilus = _read_nautilus(read) if final_sampler == "nautilus" else None
    nuts = _read_nuts(read) if final_sampler == "nuts" else None
    if final_sampler == "emcee":
        # The final emcee round uses the same settings as the tempered ones
        logger.info("Final sampler is emcee, so using the same settings as "
                    "the intermediate sampling cycles")

    return RoseSettings(
        preset=preset,
        final_sampler=final_sampler,
        resume=read("resume", bool, False),
        output=output,
        emulation=emulation,
        training=training,
        network=network,
        convergence=convergence,
        emcee=emcee,
        nautilus=nautilus,
        nuts=nuts,
    )


def _read_output(read: _Reader, output: Any) -> OutputSettings:
    base = getattr(output, "filename_base", "")
    if base:
        save_dir = read("save_dir", str, base + ".rose_output")
    else:
        save_dir = read("save_dir", str, "")

    if not save_dir:
        # Models still need a directory during the run (training always
        # writes a model file), so use a fresh temporary one.
        save_dir = tempfile.mkdtemp(prefix="rose_emulator_")
        logger.warning("The output has no file name, so ROSE outputs will not "
                       "be kept; set save_dir to keep them. Models are written "
                       f"to the temporary directory {save_dir}")
        return OutputSettings(save_dir=save_dir, save_output=SAVE_NONE)

    choice = read.choices("save_output", str, ["", "all", "last", "none"], "all")
    if choice in ("", "none"):
        save_output = SAVE_NONE
    elif choice == "last":
        save_output = SAVE_MODEL
    else:
        save_output = SAVE_ALL
    if save_output != SAVE_NONE:
        mkdir(save_dir)
    return OutputSettings(save_dir=save_dir, save_output=save_output)


def _read_emulation(read: _Reader) -> EmulationSettings:
    def key_list(option):
        raw = read(option, str, "")
        return [tuple(k.split(".")) for k in raw.split()] if raw else []

    keys = key_list("keys")
    error_keys = key_list("error_keys")
    if error_keys and len(error_keys) != len(keys):
        raise ValueError(
            f"error_keys length ({len(error_keys)}) must match "
            f"keys length ({len(keys)})"
        )

    # A single directory/base path (applied to all likelihoods) or
    # per-likelihood 'name:path' tokens, e.g.
    #   load_emu_filename = planck:/a/emumodel_5/planck desi_bao:/b/emumodel_5/desi_bao
    load_emu_filename = _parse_per_likelihood(
        read("load_emu_filename", str, ""), str, default=""
    )
    trained_before = read("trained_before", bool, False)
    if trained_before and not load_emu_filename:
        raise ValueError("trained_before=true requires load_emu_filename to be specified")

    return EmulationSettings(
        keys=keys,
        fixed_keys=key_list("fixed_keys"),
        error_keys=error_keys,
        last_emulated_module=read("last_emulated_module", str, ""),
        prior_module=read("prior_module", str, ""),
        trained_before=trained_before,
        load_emu_filename=load_emu_filename,
        # When loading a pre-trained emulator into a pipeline that varies
        # extra parameters the emulator does not depend on (e.g. combining a
        # CMB-only planck emulator with supernova_params--m), ignore those
        # extra parameters at prediction time instead of raising.
        ignore_missing_emu_params=read("ignore_missing_emu_params", bool, True),
    )


def _read_training(read: _Reader, pipeline: Any) -> TrainingSettings:
    iterations = read("iterations", int, read.preset_default("iterations", 4))
    # Training-set sizes scale with the number of varied parameters.
    initial_size = read(
        "initial_size", int,
        read.preset_default("initial_size", max(1000, 300 * read.ndim)),
    )
    resample_size = read("resample_size", int, initial_size // 2)

    raw_tempering = read("tempering", str, "")
    if raw_tempering == "":
        tempering = np.linspace(0.05, 1.0, iterations)
    else:
        tempering = _parse_number_list(raw_tempering, float)
    if len(tempering) != iterations:
        raise ValueError(f"Tempering param must have same number of values as max_iterations ({iterations})")
    if tempering[-1] != 1.0:
        raise ValueError("Final tempering value must be 1. You gave: " + raw_tempering)
    logger.info(f"Tempering schedule: {tempering}")

    # 0 means a different seed each run
    seed = read("seed", int, 0) or None

    # Resample mixture: fraction of new training points from tempered HPD
    # (rest = HPD base with weak-param coordinates redrawn from the prior).
    # Blank → automatic schedule from ``iterations`` (see
    # ``default_resample_hpd_fractions``).
    fractions = _parse_number_list(
        read("resample_hpd_fractions", str, ""), float, default=None
    )
    if fractions is None:
        fractions = default_resample_hpd_fractions(max(iterations - 1, 0))
    # Varied parameters whose unit-cube coordinates are redrawn from the
    # prior on the explore half of each resample. Empty → 100% HPD.
    weak_params = _parse_name_list(read("resample_weak_params", str, ""))
    weak_indices = resolve_param_indices(pipeline, weak_params)
    if weak_indices:
        logger.info(
            f"Resample mixture enabled: weak params {([str(pipeline.varied_params[i]) for i in weak_indices])} (indices {weak_indices}); "
            f"HPD fractions per resample step: {([f'{x:.2f}' for x in fractions])}",
        )

    settings = TrainingSettings(
        iterations=iterations,
        tempering=tempering,
        seed=seed,
        initial_size=initial_size,
        resample_size=resample_size,
        chi2_cut_off=read("chi2_cut_off", float, 1e6),
        # Test points are collected once, in the last training iteration,
        # from the credible region of the one-before-last chain.
        final_test_size=read("final_test_size", int, int(0.8 * resample_size)),
        # Fraction of the chain (ranked by posterior) that defines the
        # tempered HPD region used for training/test resampling.
        test_credible_fraction=read("test_credible_fraction", float, 0.95),
        # Split the tempered HPD into this many equal-mass log-posterior
        # shells and draw volume-uniform Latin-hypercube points in each.
        resample_hpd_nshells=read("resample_hpd_nshells", int, 4),
        # Mahalanobis-radius quantile of shell points used as the ellipsoid
        # boundary (1.0 = max distance in the shell).
        resample_hpd_radius_quantile=read("resample_hpd_radius_quantile", float, 0.95),
        resample_hpd_fractions=fractions,
        resample_weak_params=weak_params,
        resample_weak_param_indices=weak_indices,
        # Before training the final emulator, optionally drop early training
        # points whose true chi2 is much worse than the last iteration's.
        remove_outliers=read("remove_outliers", bool, False),
        outlier_chi2_factor=read("outlier_chi2_factor", float, 2.5),
        outlier_prune_n_early=read("outlier_prune_n_early", int, 2),
    )

    s = settings
    if s.iterations < 1:
        raise ValueError("iterations must be >= 1")
    if s.initial_size < 10:
        raise ValueError("initial_size must be >= 10")
    if s.resample_size < 1:
        raise ValueError("resample_size must be >= 1")
    if s.final_test_size < 0:
        raise ValueError("final_test_size must be >= 0 (use 0 to disable test collection)")
    if not (0.0 < s.test_credible_fraction <= 1.0):
        raise ValueError("test_credible_fraction must be in (0, 1]")
    if s.resample_hpd_nshells < 1:
        raise ValueError("resample_hpd_nshells must be >= 1")
    if not (0.0 < s.resample_hpd_radius_quantile <= 1.0):
        raise ValueError("resample_hpd_radius_quantile must be in (0, 1]")
    n_resample = max(s.iterations - 1, 0)
    if len(s.resample_hpd_fractions) != n_resample:
        raise ValueError(
            f"resample_hpd_fractions length ({len(s.resample_hpd_fractions)}) "
            f"must equal iterations-1 ({n_resample})"
        )
    if any(not (0.0 <= float(f) <= 1.0) for f in s.resample_hpd_fractions):
        raise ValueError("resample_hpd_fractions entries must be in [0, 1]")
    if s.outlier_chi2_factor <= 1.0:
        raise ValueError(
            "outlier_chi2_factor must be > 1 (threshold is "
            "factor * max(chi2 of last training iteration))"
        )
    if s.outlier_prune_n_early < 1:
        raise ValueError("outlier_prune_n_early must be >= 1")
    return settings


def _read_convergence(read: _Reader, pipeline: Any, training: TrainingSettings) -> ConvergenceSettings:
    # Final-stage convergence (opt-in via kl_convergence = T).
    # The held-out test set is never folded into training. After the last
    # tempered train, ROSE scores Δχ² on that holdout and stops when
    # MAD(Δχ² − median) <= delta_chi2_mad_threshold (and, if set, the
    # optional max|r| hard cap). If not, it adds new HPD training points
    # and retrains up to kl_max_retrain times.
    # With kl_convergence_chain = T, each (re)trained emulator also gets an
    # untempered final_sampler chain; Jeffreys KL on kl_params vs the
    # previous chain can stop the loop when < kl_threshold.
    ndim = len(pipeline.varied_params)

    # Parameters to drop from the default "selected" KL subspace. Blank
    # defaults to ``resample_weak_params``. Set ``none`` to keep all.
    exclude_tokens = _parse_name_list(read("kl_exclude_params", str, ""))
    if exclude_tokens and exclude_tokens[0].lower() in ("none", "off", "false", "f"):
        exclude_params, exclude_indices = [], []
    elif exclude_tokens:
        exclude_params = exclude_tokens
        exclude_indices = resolve_param_indices(pipeline, exclude_params)
    else:
        exclude_params = list(training.resample_weak_params)
        exclude_indices = list(training.resample_weak_param_indices)

    # Optional include-list for the selected KL subspace / chain-KL stop.
    # When blank, selected = all varied minus kl_exclude_params.
    kl_params = _parse_name_list(read("kl_params", str, ""))
    if kl_params:
        kl_param_indices = resolve_param_indices(pipeline, kl_params)
    else:
        kl_param_indices = [i for i in range(ndim) if i not in set(exclude_indices)]
    if not kl_param_indices:
        raise ValueError(
            "kl_params / kl_exclude_params leave no parameters for the "
            "selected KL subspace; unset some exclusions or set "
            "kl_exclude_params = none"
        )
    logger.info(
        f"KL selected subspace ({len(kl_param_indices)} params): {([str(pipeline.varied_params[i]) for i in kl_param_indices])}",
    )
    if exclude_indices and not kl_params:
        logger.info(
            f"KL default exclusions {([str(pipeline.varied_params[i]) for i in exclude_indices])} (indices {exclude_indices})",
        )

    s = ConvergenceSettings(
        kl_convergence=read("kl_convergence", bool,
                            read.preset_default("kl_convergence", False)),
        kl_convergence_chain=read("kl_convergence_chain", bool, False),
        kl_threshold=read("kl_threshold", float, 0.1),
        kl_max_retrain=read("kl_max_retrain", int, 5),
        kl_extra_size=read("kl_extra_size", int, training.resample_size),
        kl_n_samples=read("kl_n_samples", int, 7000),
        delta_chi2_mad_threshold=read("delta_chi2_mad_threshold", float, 1.0),
        # Optional hard cap on debiased residuals r_i = Δχ²_i − median, to
        # catch rare catastrophic failures that MAD alone can miss.
        delta_chi2_max_abs_r=read("delta_chi2_max_abs_r", float, 0.0),
        # Neighbour order for the k-NN KL estimator.
        kl_knn_k=read("kl_knn_k", int, 10),
        # Subtract a same-distribution "null" k-NN KL from the cross-chain
        # estimate, removing most of its positive finite-sample bias.
        kl_knn_debias=read("kl_knn_debias", bool, True),
        kl_exclude_params=exclude_params,
        kl_exclude_param_indices=exclude_indices,
        kl_params=kl_params,
        kl_param_indices=kl_param_indices,
    )

    if s.kl_threshold <= 0:
        raise ValueError("kl_threshold must be > 0")
    if s.kl_max_retrain < 0:
        raise ValueError("kl_max_retrain must be >= 0")
    if s.kl_extra_size < 1:
        raise ValueError("kl_extra_size must be >= 1")
    if s.kl_n_samples < 10:
        raise ValueError("kl_n_samples must be >= 10")
    if s.kl_knn_k < 1:
        raise ValueError("kl_knn_k must be >= 1")
    if s.delta_chi2_mad_threshold <= 0:
        raise ValueError("delta_chi2_mad_threshold must be > 0")
    if s.kl_convergence_chain and not s.kl_convergence:
        logger.warning(
            "kl_convergence_chain=T has no effect unless kl_convergence=T"
        )
    return s


def _read_emcee(read: _Reader, training: TrainingSettings) -> EmceeSettings:
    ndim = read.ndim
    s = EmceeSettings(
        # emcee needs an even number of walkers, at least 2*ndim.
        walkers=read("emcee_walkers", int, max(32, 4 * ndim)),
        # Maximum steps per walker; sampling stops earlier once the
        # autocorrelation time has converged.
        samples=read("emcee_samples", int, read.preset_default("emcee_samples", 2000)),
        burn=read("emcee_burn", float, 0.3),
        thin=read("emcee_thin", int, 1),
    )
    if s.walkers >= training.initial_size:
        raise ValueError("emcee_walkers must be < initial_size for proper initialization")
    if s.walkers < 2 * ndim:
        logger.warning(f"emcee_walkers ({s.walkers}) < 2*ndim ({2*ndim}) "
                       "may lead to poor sampling")
    if s.samples < 100:
        logger.warning(f"emcee_samples ({s.samples}) is very small")
    if not (0 <= s.burn <= 1) and s.burn >= s.samples:
        raise ValueError("emcee_burn must be fraction in [0,1] or integer < emcee_samples")
    if s.thin < 1:
        raise ValueError("emcee_thin must be >= 1")
    return s


def _read_network(read: _Reader, pipeline: Any, emulation: EmulationSettings) -> NetworkSettings:
    """Network options. Most accept a single value applied to all likelihoods,
    or per-likelihood overrides using 'name:value' tokens, e.g.::

        data_transformation = lsst:signed_log_norm desi_bao:log_norm
        n_pca = lsst:64 default:32
        batch_sizes = lsst:64,64,64 desi_bao:32
    """
    # amplitude_prefactor_spectra: probe names in data_sets order, used only
    # when CosmoSIS does not store data_vector/<like>_name (<= 3.19).
    amp_spectra_raw = read(
        "amplitude_prefactor_spectra", str, "shear_cl galaxy_shear_cl galaxy_cl"
    )
    if amp_spectra_raw and any(":" in tok for tok in str(amp_spectra_raw).split()):
        amp_spectra = _parse_per_likelihood(amp_spectra_raw, str)
    else:
        amp_spectra = str(amp_spectra_raw).strip()

    trunk_params = _parse_name_list(read("trunk_params", str, ""))

    s = NetworkSettings(
        # MLP, EmbMLP, SharedTrunkMLP or SharedTrunkEmbMLP; see sampler.yaml
        nn_model=_parse_per_likelihood(read("nn_model", str, "MLP"), str),
        n_hidden=_parse_number_list_setting(
            read("n_hidden", str, read.preset_default("n_hidden", "512 512 512 512")), int
        ),
        # Per-probe head widths (shared-trunk models only); blank defaults the
        # heads to the last two trunk widths.
        head_n_hidden=_parse_number_list_setting(read("head_n_hidden", str, ""), int),
        trunk_skip_connection=read("trunk_skip_connection", bool, True),
        # Blank: every varied cosmological_parameters parameter
        trunk_params=trunk_params or None,
        embedding_dim=_parse_per_likelihood(read("embedding_dim", str, "4"), int),
        data_transformation=_parse_per_likelihood(
            read("data_transformation", str, "log_norm"), str
        ),
        n_pca=_parse_per_likelihood(read("n_pca", str, "32"), int),
        loss_function=_parse_per_likelihood(read("loss_function", str, "standard"), str),
        amplitude_prefactor=_parse_per_likelihood(read("amplitude_prefactor", str, "F"), str),
        amplitude_prefactor_spectra=amp_spectra,
        spectrum_emulators=_parse_per_likelihood(read("spectrum_emulators", str, "F"), str),
        n_cycles_per_training=_parse_per_likelihood(
            read("n_cycles_per_training", str,
                 read.preset_default("n_cycles_per_training", "5")), int
        ),
        # A single value is broadcast to every training cycle
        batch_sizes=_parse_number_list_setting(read("batch_sizes", str, "32"), int),
        validation_split=_parse_per_likelihood(read("validation_split", str, "0.1"), float),
        learning_rates=_parse_number_list_setting(read("learning_rates", str, ""), float),
        gradient_accumulation_steps=_parse_number_list_setting(
            read("gradient_accumulation_steps", str, ""), int
        ),
        patience_values=_parse_number_list_setting(
            read("patience_values", str, read.preset_default("patience_values", "")), int
        ),
        max_epochs=_parse_number_list_setting(
            read("max_epochs", str, read.preset_default("max_epochs", "")), int
        ),
    )

    for model in _setting_values(s.nn_model):
        if model not in ("MLP", "EmbMLP", "SharedTrunkMLP", "SharedTrunkEmbMLP"):
            raise ValueError(
                f"nn_model must be one of 'MLP', 'EmbMLP', "
                f"'SharedTrunkMLP', 'SharedTrunkEmbMLP'; got {model!r}"
            )
    for widths in _setting_values(s.head_n_hidden):
        if widths is not None and (not widths or any(n < 1 for n in widths)):
            raise ValueError(
                "head_n_hidden must be a non-empty list of integers >= 1 "
                "(or blank to derive it from n_hidden)"
            )
    for dim in _setting_values(s.embedding_dim):
        if dim < 1:
            raise ValueError(f"embedding_dim must be >= 1; got {dim}")
    for widths in _setting_values(s.n_hidden):
        if not widths or any(n < 1 for n in widths):
            raise ValueError(
                "n_hidden must be a non-empty list of integers >= 1 "
                "(for every likelihood)"
            )
    if any(v < 1 for v in _setting_values(s.n_cycles_per_training)):
        raise ValueError("n_cycles_per_training must be >= 1 (for every likelihood)")
    for sizes in _setting_values(s.batch_sizes):
        if not sizes or any(v < 1 for v in sizes):
            raise ValueError(
                "batch_sizes must be a non-empty list of integers >= 1 "
                "(for every likelihood)"
            )
    if any(not (0.0 < v < 1.0) for v in _setting_values(s.validation_split)):
        raise ValueError("validation_split must be in (0, 1) (for every likelihood)")

    _validate_training_schedule_lists(s)
    _validate_loss_transform_compatibility(s, pipeline)

    if emulation.keys:
        if any(isinstance(v, str) and v.startswith("weighted")
               for v in _setting_values(s.loss_function)):
            raise ValueError("Weighted loss function can only be used with full data vector "
                             "(empty keys parameter)")
        if any(isinstance(v, str) and v in ("weighted_norm", "weighted_median_norm")
               for v in _setting_values(s.data_transformation)):
            raise ValueError(
                "weighted_norm / weighted_median_norm can only be used with the "
                "full data vector (empty keys parameter); they need the "
                "likelihood inverse covariance"
            )
    return s


def _read_nautilus(read: _Reader) -> NautilusSettings:
    ndim = read.ndim
    n_live = read("nautilus_n_live", int, 2000)
    n_batch = read("nautilus_n_batch", int, 100)
    s = NautilusSettings(
        n_live=n_live,
        n_update=read("nautilus_n_update", int, n_live),
        enlarge_per_dim=read("nautilus_enlarge_per_dim", float, 1.1),
        n_points_min=read("nautilus_n_points_min", int, ndim + 50),
        split_threshold=read("nautilus_split_threshold", float, 100.0),
        n_networks=read("nautilus_n_networks", int, 4),
        n_batch=n_batch,
        f_live=read("nautilus_f_live", float, 0.01),
        n_shell=read("nautilus_n_shell", int, n_batch),
        n_eff=read("nautilus_n_eff", float, 10000.0),
        n_like_max=read("nautilus_n_like_max", int, 10000000000000000000000),
        discard_exploration=read("nautilus_discard_exploration", bool, True),
    )
    if s.n_live < 2 * ndim:
        logger.warning(f"nautilus_n_live ({s.n_live}) < 2*ndim ({2*ndim}) "
                       "may lead to poor sampling")
    if s.n_points_min < ndim:
        raise ValueError("nautilus_n_points_min must be >= ndim")
    if s.n_eff < 100:
        logger.warning(f"nautilus_n_eff ({s.n_eff}) is very small")
    logger.info(f"Nautilus configured for final iteration: n_live={s.n_live}, "
                f"n_eff={s.n_eff}")
    return s


# NUTS options from earlier versions of ROSE: TFP NUTS (nuts_*) and the
# jax2tf NumPyro path (numpyro_*). The old names are still read.
NUTS_OPTION_ALIASES = {
    "nuts_num_warmup": ["numpyro_num_warmup", "nuts_num_burnin_steps"],
    "nuts_num_samples": ["numpyro_num_samples", "nuts_num_results"],
    "nuts_num_chains": ["numpyro_num_chains"],
    "nuts_target_accept_prob": ["numpyro_target_accept_prob"],
    "nuts_max_tree_depth": ["numpyro_max_tree_depth"],
    "nuts_sample_unit_space": ["numpyro_sample_unit_space"],
    "nuts_progress_bar": ["numpyro_progress_bar"],
    "nuts_chain_method": ["numpyro_chain_method"],
    "nuts_pilot_chain": ["numpyro_pilot_chain"],
}
# TFP NUTS options with no NumPyro equivalent
REMOVED_NUTS_OPTIONS = [
    "nuts_num_adaptation_steps",
    "nuts_fixed_step_size",
    "nuts_max_energy_diff",
    "nuts_unrolled_leapfrog_steps",
    "nuts_parallel_iterations",
    "nuts_progress_interval",
]


def _read_nuts(read: _Reader) -> NutsSettings:
    """NumPyro's NUTS for the final round, differentiating through the JAX
    emulators. Step size and mass matrix are adapted during warm-up."""
    for option in REMOVED_NUTS_OPTIONS:
        if read.has(option):
            logger.warning(
                f"Option {option} is no longer used: NUTS now runs in "
                "NumPyro, which adapts the step size and mass matrix "
                "throughout nuts_num_warmup"
            )

    def nuts_option(option, option_type, default):
        """Read a NUTS option, accepting the older name if the new one is unset."""
        if not read.has(option):
            for alias in NUTS_OPTION_ALIASES.get(option, []):
                if read.has(alias):
                    logger.warning(f"Option {alias} is now called {option}")
                    return read(alias, option_type, default)
        return read(option, option_type, default)

    s = NutsSettings(
        num_warmup=nuts_option("nuts_num_warmup", int, 1000),
        num_samples=nuts_option("nuts_num_samples", int, 2000),
        num_chains=nuts_option("nuts_num_chains", int, 4),
        target_accept_prob=nuts_option("nuts_target_accept_prob", float, 0.8),
        max_tree_depth=nuts_option("nuts_max_tree_depth", int, 10),
        step_size=read("nuts_step_size", float, 1.0),
        use_fixed_step_size=read("nuts_use_fixed_step_size", bool, False),
        # none: identity mass matrix; diagonal or dense: adapted during
        # warm-up, starting from the previous ROSE chain's covariance.
        mass_matrix=read.choices(
            "nuts_mass_matrix", str, ["none", "diagonal", "dense"], "dense"
        ),
        sample_unit_space=nuts_option("nuts_sample_unit_space", bool, True),
        progress_bar=nuts_option("nuts_progress_bar", bool, True),
        # vectorized runs the chains in lockstep on one device, which suits a
        # cheap emulator likelihood.
        chain_method=nuts_option("nuts_chain_method", str, "vectorized"),
        # Chain file for the starting points and initial mass matrix when
        # there is no chain from an earlier round in memory.
        pilot_chain=nuts_option("nuts_pilot_chain", str, ""),
    )
    if s.chain_method not in ("parallel", "sequential", "vectorized"):
        raise ValueError(
            "nuts_chain_method must be parallel, sequential or vectorized, "
            f"not {s.chain_method!r}"
        )
    if s.num_warmup < 0:
        raise ValueError("nuts_num_warmup must be >= 0")
    if s.num_samples < 100:
        logger.warning(f"nuts_num_samples ({s.num_samples}) is very small")
    if s.num_chains < 1:
        raise ValueError("nuts_num_chains must be >= 1")
    if not (0.5 <= s.target_accept_prob <= 0.99):
        raise ValueError("nuts_target_accept_prob should be in (0.5, 0.99)")
    if s.max_tree_depth < 1:
        raise ValueError("nuts_max_tree_depth must be >= 1")
    if s.step_size <= 0:
        raise ValueError("nuts_step_size must be > 0")
    logger.info(
        f"NUTS configured: warmup={s.num_warmup}, "
        f"samples={s.num_samples}, chains={s.num_chains}, "
        f"target_accept={s.target_accept_prob}, "
        f"max_tree_depth={s.max_tree_depth}, "
        f"mass_matrix={s.mass_matrix}, "
        f"unit_space={s.sample_unit_space}, "
        f"chain_method={s.chain_method}"
    )
    return s


def _validate_loss_transform_compatibility(s: NetworkSettings, pipeline: Any) -> None:
    """Reject incompatible loss_function / data_transformation / nn_model combos.

    ``weighted_w_cov`` assumes a single global map from physical data + C
    into NN feature space. That breaks for:

    * ``amplitude_prefactor=T`` (θ-dependent amplitude divide before
      transform; physical ``d`` / ``C^{-1}`` are not in feature space)
    * ``PCA`` / ``PCA_per_bin`` (reduced feature space; LINNA cov transform
      is not implemented for PCA coefficients)
    """
    ok_transforms = ("weighted_norm", "weighted_median_norm", "norm")
    pca_transforms = ("PCA", "PCA_per_bin")

    like_names: List[str] = []
    pipe_names = getattr(pipeline, "likelihood_names", None)
    if pipe_names and pipe_names != "no_likelihood_names_sentinel":
        like_names = [str(n) for n in pipe_names]
    for option in ("loss_function", "data_transformation", "amplitude_prefactor",
                   "nn_model", "spectrum_emulators"):
        setting = getattr(s, option)
        if isinstance(setting, dict):
            like_names.extend(k for k in setting.keys() if k != "__default__")
    like_names = sorted(set(like_names)) or ["*"]

    for name in like_names:
        try:
            loss = str(s.get("loss_function", name)).strip()
            transform = str(s.get("data_transformation", name)).strip()
            amp_raw = s.get("amplitude_prefactor", name)
            model = str(s.get("nn_model", name)).strip()
            split_raw = s.get("spectrum_emulators", name)
        except KeyError:
            # Per-likelihood dict without this name and without __default__:
            # leave for train-time resolution.
            continue

        label = "all likelihoods" if name == "*" else f"likelihood '{name}'"
        if model == "EmbMLP" and transform in pca_transforms:
            raise ValueError(
                f"Incompatible ROSE settings for {label}: "
                f"nn_model=EmbMLP cannot be combined with "
                f"data_transformation={transform}. EmbMLP predicts one "
                "tomographic bin pair's ell nodes at a time, but PCA "
                "coefficients have no bin-pair structure."
            )
        shared_trunk = model in ("SharedTrunkMLP", "SharedTrunkEmbMLP")
        if shared_trunk and transform in pca_transforms:
            raise ValueError(
                f"Incompatible ROSE settings for {label}: "
                f"nn_model={model} cannot be combined with "
                f"data_transformation={transform}. Each head predicts one "
                "probe's modes, but PCA coefficients mix probes and have "
                "no per-probe structure."
            )
        if shared_trunk and parse_bool_flag(split_raw, "spectrum_emulators"):
            raise ValueError(
                f"Incompatible ROSE settings for {label}: "
                f"nn_model={model} cannot be combined with "
                "spectrum_emulators=T. Both split the theory vector by "
                "probe; the shared trunk keeps them in one network so the "
                "cosmology is learned once instead of once per probe. Set "
                "spectrum_emulators=F."
            )
        if loss != "weighted_w_cov":
            continue

        if parse_bool_flag(amp_raw, "amplitude_prefactor"):
            raise ValueError(
                f"Incompatible ROSE settings for {label}: "
                "loss_function=weighted_w_cov cannot be combined with "
                "amplitude_prefactor=T. The LINNA cov-weighted loss maps the "
                "physical data vector / C^{-1} into feature space, but "
                "amplitude_prefactor applies a θ-dependent divide before "
                "data_transformation. Use loss_function=standard with "
                "amplitude_prefactor, or turn amplitude_prefactor off."
            )
        if transform in pca_transforms:
            raise ValueError(
                f"Incompatible ROSE settings for {label}: "
                f"loss_function=weighted_w_cov cannot be combined with "
                f"data_transformation={transform}. weighted_w_cov currently "
                f"supports only {list(ok_transforms)}. Use "
                "loss_function=standard with PCA / PCA_per_bin."
            )
        if transform not in ok_transforms:
            raise ValueError(
                f"Incompatible ROSE settings for {label}: "
                f"loss_function=weighted_w_cov requires data_transformation "
                f"in {list(ok_transforms)}; got {transform!r}."
            )


def _validate_training_schedule_lists(s: NetworkSettings) -> None:
    """Ensure optional schedule lists agree with n_cycles_per_training.

    Supports global and per-likelihood forms. Per-likelihood length checks
    that cannot be resolved here (e.g. a schedule entry whose likelihood is
    not listed in ``n_cycles_per_training``) are re-checked when training
    each emulator.
    """
    schedules = (
        ("learning_rates", s.learning_rates, lambda v: v > 0, False),
        ("batch_sizes", s.batch_sizes, lambda v: v >= 1, True),
        ("gradient_accumulation_steps", s.gradient_accumulation_steps,
         lambda v: v >= 1, False),
        ("patience_values", s.patience_values, lambda v: v >= 1, False),
        ("max_epochs", s.max_epochs, lambda v: v >= 1, False),
    )
    n_cycles = s.n_cycles_per_training
    for name, setting, ok, allow_broadcast in schedules:
        if setting is None:
            continue
        for values in _setting_values(setting):
            if not values:
                raise ValueError(f"{name} must be a non-empty list when set")
            if any(not ok(v) for v in values):
                raise ValueError(f"{name} contains an invalid value: {values}")

        items = list(setting.items()) if isinstance(setting, dict) else [("*", setting)]
        for label, values in items:
            if label == "*":
                expected_lengths = list(_setting_values(n_cycles))
            elif label == "__default__":
                if isinstance(n_cycles, dict):
                    expected_lengths = (
                        [n_cycles["__default__"]] if "__default__" in n_cycles else []
                    )
                else:
                    expected_lengths = [n_cycles]
            else:
                try:
                    expected_lengths = [for_likelihood(n_cycles, label)]
                except KeyError:
                    expected_lengths = []
            for n in expected_lengths:
                if allow_broadcast and len(values) == 1:
                    continue
                if len(values) != n:
                    where = "globally" if label == "*" else f"for '{label}'"
                    raise ValueError(
                        f"{name} {where} has length {len(values)} but "
                        f"n_cycles_per_training is {n}; schedule "
                        "lists must match n_cycles_per_training"
                        + (" (or be a single value to broadcast)"
                           if allow_broadcast else "")
                    )
