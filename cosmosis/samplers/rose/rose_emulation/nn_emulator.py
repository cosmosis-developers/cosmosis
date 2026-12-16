"""
CosmoSIS Neural Network Emulator Implementation

This module provides neural network emulators for cosmological calculations,
supporting Multi-Layer Perceptron (MLP) architecture.
The emulators can be trained on cosmological data vectors and used for fast
predictions during parameter estimation.

Each network's forward pass is written once, as a function of its parameters,
its input and an array module: ``numpy`` for ordinary predictions (in float64,
with no compilation step), or ``jax.numpy`` for training and for gradients in
the NUTS sampler. Training uses JAX and optax.

Authors: CosmoSIS Team
License: BSD 2-Clause
"""

import os
import logging
from typing import Dict, List, Tuple, Optional, Any, Union

import numpy as np
from sklearn.decomposition import IncrementalPCA
import scipy
import scipy.stats

from .utils import SIGNED_LOG_NORM_TRANSFORM_SCALE, import_jax, parse_bool_flag
# Configure logging
logger = logging.getLogger(__name__)

# Network parameters are stored and trained in single precision
DTYPE = np.float32

# Version of the saved network format. Version 2 is the first JAX version;
# networks saved by the TensorFlow versions of ROSE need retraining.
NETWORK_FORMAT_VERSION = 2

# Value for the signed log norm transform
# optimised for 3x2pt with C_ell ~1e-11-1e-9
s = SIGNED_LOG_NORM_TRANSFORM_SCALE


def activation(x, alpha, beta, xp=np):
    """The CosmoPower activation, with learnable ``alpha`` and ``beta``.

    ``(beta + (1 - beta) * sigmoid(alpha * x)) * x``
    """
    sigmoid_part = 1.0 / (1.0 + xp.exp(-alpha * x))
    return (beta + (1.0 - beta) * sigmoid_part) * x


def dense_block(h, W, b, alphas, betas, xp=np):
    """Run one stack of dense layers.

    Layers past ``len(alphas)`` are linear, so a block with one fewer
    activation than layers ends in a linear output layer.
    """
    for i in range(len(W)):
        h = h @ W[i] + b[i]
        if i < len(alphas):
            h = activation(h, alphas[i], betas[i], xp)
    return h


def random_dense_block(widths: List[int], activate_last: bool = False) -> Dict[str, list]:
    """Initial weights for a dense block with the given layer widths.

    Weights are drawn from NumPy's global random state, so seeding NumPy makes
    training reproducible.
    """
    n_layers = len(widths) - 1
    n_activated = n_layers if activate_last else n_layers - 1
    return {
        "W": [np.random.normal(0.0, 1e-3, (widths[i], widths[i + 1])).astype(DTYPE)
              for i in range(n_layers)],
        "b": [np.zeros(widths[i + 1], dtype=DTYPE) for i in range(n_layers)],
        "alphas": [np.random.normal(size=widths[i + 1]).astype(DTYPE)
                   for i in range(n_activated)],
        "betas": [np.random.normal(size=widths[i + 1]).astype(DTYPE)
                  for i in range(n_activated)],
    }


def dense_block_size(widths: List[int], activate_last: bool = False) -> int:
    """Number of parameters in a dense block."""
    n_layers = len(widths) - 1
    n_activated = n_layers if activate_last else n_layers - 1
    total = sum(widths[i] * widths[i + 1] + widths[i + 1] for i in range(n_layers))
    return total + sum(2 * widths[i + 1] for i in range(n_activated))


def tree_map(fn, tree):
    """Apply ``fn`` to every array in nested dicts and lists of arrays.

    A NumPy-only version of ``jax.tree_util.tree_map``, so that loading and
    using a saved network does not need JAX.
    """
    if isinstance(tree, dict):
        return {k: tree_map(fn, v) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return [tree_map(fn, v) for v in tree]
    return fn(tree)


class CosmoPowerNN:
    """Main neural network model for cosmological emulation.

    This class implements the plain MLP architecture for emulating
    cosmological calculations. It handles data preprocessing, training,
    and prediction with comprehensive error handling and logging.

    The trainable parameters are held in ``self.params``, nested dicts and
    lists of NumPy arrays (``W``, ``b``, ``alphas``, ``betas`` for the MLP).
    Training converts them to JAX arrays and back.

    The 3x2pt architectures (EmbMLP, SharedTrunkMLP, SharedTrunkEmbMLP)
    are subclasses in ``three_by_two/networks.py`` that override the
    architecture hooks: ``_configure_architecture``, ``_build_network``
    (which sets the layer layout and returns initial parameters), ``_core``,
    ``_architecture_save_entries``,
    ``_restore_architecture`` and ``_print_architecture_summary``.
    Use :func:`network_class` or :func:`load_network` to get the right one.

    Args:
        parameters: List of parameter names
        modes: List of mode/feature names
        parameters_mean: Mean values for parameter normalization
        parameters_std: Standard deviation for parameter normalization
        features_mean: Mean values for feature normalization
        features_std: Standard deviation for feature normalization
        n_hidden: Hidden layer sizes for MLP architecture
        restore: Whether to restore from saved model
        restore_filename: Filename for model restoration
        verbose: Whether to print detailed information
        architecture_type: 'MLP', 'EmbMLP', 'SharedTrunkMLP' or 'SharedTrunkEmbMLP'
        architecture_options: Extra options for the 3x2pt architectures,
            passed to ``_configure_architecture``
    """

    def __init__(self,
                 parameters: Optional[List[str]] = None,
                 modes: Optional[List[str]] = None,
                 parameters_mean: Optional[np.ndarray] = None,
                 parameters_std: Optional[np.ndarray] = None,
                 features_mean: Optional[np.ndarray] = None,
                 features_std: Optional[np.ndarray] = None,
                 n_hidden: List[int] = [512, 512, 512],
                 restore: bool = False,
                 restore_filename: Optional[str] = None,
                 verbose: bool = False,
                 architecture_type: str = "MLP",
                 loss_function: str = "standard",
                 loss_data_feat: Optional[np.ndarray] = None,
                 loss_inv_feat: Optional[np.ndarray] = None,
                 architecture_options: Optional[Dict[str, Any]] = None):

        self.architecture_type = architecture_type
        self._configure_architecture(**(architecture_options or {}))
        self.verbose = verbose
        self.loss_data_feat = None
        self.loss_inv_feat = None
        self.n_loss_modes = None
        if loss_function == "weighted_w_cov":
            # Match linna.util.Auxilleryfunc / Loss_fn (github.com/chto/linna):
            # compare NN vs M in *feature* space with C^{-1} transformed to that
            # space; floor χ²(M,d) at 0.5 * n_modes.
            if loss_data_feat is None or loss_inv_feat is None:
                raise ValueError(
                    "loss_function='weighted_w_cov' requires loss_data_feat and "
                    "loss_inv_feat (feature-space data and C^{-1}, as in LINNA)"
                )
            d_feat = np.atleast_1d(np.asarray(loss_data_feat, dtype=np.float64))
            ic_feat = np.atleast_2d(np.asarray(loss_inv_feat, dtype=np.float64))
            if ic_feat.shape != (d_feat.shape[0], d_feat.shape[0]):
                raise ValueError(
                    "loss_data_feat / loss_inv_feat shape mismatch: "
                    f"d={d_feat.shape}, inv={ic_feat.shape}"
                )
            self.n_loss_modes = int(d_feat.shape[0])
            self.loss_data_feat = d_feat.astype(DTYPE)
            self.loss_inv_feat = ic_feat.astype(DTYPE)
        elif loss_function != "standard":
            raise ValueError(f"Unknown loss_function type: {loss_function}")
        self.loss_function = loss_function

        if restore:
            if not restore_filename:
                raise ValueError("restore_filename must be provided when restore=True")
            self.restore(restore_filename)
            # Sets the layer layout; the restored weights replace the
            # random initial ones.
            self._build_network()
        else:
            self._initialize_from_parameters(
                parameters, modes, parameters_mean, parameters_std,
                features_mean, features_std, n_hidden
            )
            self.params = self._build_network()

        if self.verbose:
            self._print_initialization_info()

    def _initialize_from_parameters(self,
                                  parameters: List[str],
                                  modes: List[str],
                                  parameters_mean: np.ndarray,
                                  parameters_std: np.ndarray,
                                  features_mean: np.ndarray,
                                  features_std: np.ndarray,
                                  n_hidden: List[int]) -> None:
        """Initialize model from provided parameters."""
        if not parameters:
            raise ValueError("parameters must be provided when not restoring")

        self.parameters = parameters
        self.n_parameters = len(self.parameters)
        self.modes = modes or list(range(len(features_mean))) if features_mean is not None else []
        self.n_modes = len(self.modes)
        self.n_hidden = n_hidden

        # Store normalization parameters
        self.parameters_mean_ = parameters_mean
        self.parameters_std_ = parameters_std
        self.features_mean_ = features_mean
        self.features_std_ = features_std

    def _configure_architecture(self, **options: Any) -> None:
        """Store architecture-specific options; the plain MLP has none."""
        if options:
            raise ValueError(
                f"Unexpected options for the {self.architecture_type} network: "
                f"{sorted(options)}"
            )

    def _build_network(self) -> Dict[str, Any]:
        """Set the MLP layer layout and return random initial parameters."""
        self.architecture = [self.n_parameters] + list(self.n_hidden) + [self.n_modes]
        self.n_layers = len(self.architecture) - 1
        return random_dense_block(self.architecture)

    def _print_initialization_info(self) -> None:
        """Print model initialization information."""
        info_str = (
            f"\nInitialized {self.architecture_type} model\n"
            f"Mapping {self.n_parameters} input parameters to {self.n_modes} output modes\n"
            f"Using {len(self.n_hidden)} hidden layers with {self.n_hidden} nodes\n"
        )
        logger.info(info_str)

    def _core(self, params: Dict[str, Any], x, xp=np):
        """Network body: normalized parameters to normalized features."""
        return dense_block(x, params["W"], params["b"],
                           params["alphas"], params["betas"], xp)

    def forward(self, x, params: Optional[Dict[str, Any]] = None, xp=np):
        """Network output for parameters ``x`` (batch, n_parameters).

        ``x`` has already been normalized by :class:`NNEmulator`; this
        applies the network's own input and output scalings too. Use
        ``xp=jax.numpy`` to differentiate through it.
        """
        if params is None:
            params = self.params
        x = (x - self.parameters_mean_) / self.parameters_std_
        output = self._core(params, x, xp)
        return output * self.features_std_ + self.features_mean_

    def predictions_np(self, parameters_dict: Dict[str, np.ndarray]) -> np.ndarray:
        """Make predictions using NumPy forward pass.

        Args:
            parameters_dict: Dictionary mapping parameter names to values

        Returns:
            Predicted features array
        """
        parameters_arr = self.dict_to_ordered_arr_np(parameters_dict)
        return self.forward(parameters_arr)

    def dict_to_ordered_arr_np(self, input_dict: Dict[str, np.ndarray]) -> np.ndarray:
        """Convert parameter dictionary to ordered array.

        Args:
            input_dict: Dictionary of parameter values

        Returns:
            Ordered parameter array
        """
        if self.parameters is not None:
            return np.stack([input_dict[k] for k in self.parameters], axis=1)
        else:
            return np.stack([input_dict[k] for k in input_dict], axis=1)

    def _loss(self, params, x, y, xp):
        """Training loss for a batch: RMSE, or the LINNA covariance-weighted loss."""
        predictions = self.forward(x, params, xp)
        if self.loss_function == "standard":
            return xp.sqrt(xp.mean((predictions - y) ** 2))

        # LINNA cov-weighted loss (To et al. 2022; ``linna.util.Auxilleryfunc``),
        # following https://github.com/chto/linna exactly:
        # - predictions and targets live in NN feature space (after y→y/σ and
        #   z-score / median–MAD), not physical space.
        # - C^{-1} is the inverse of the covariance transformed into that space.
        # - Loss = mean[ χ²(M,NN) / χ²(M,d) ] with
        #   χ²(M,d) ← max(χ²(M,d), 0.5 * n_modes).
        delta_m_nn = y - predictions
        delta_m_d = y - self.loss_data_feat
        chisq_mnn = xp.einsum("bi,ij,bj->b", delta_m_nn, self.loss_inv_feat, delta_m_nn)
        chisq_md = xp.einsum("bi,ij,bj->b", delta_m_d, self.loss_inv_feat, delta_m_d)
        chisq_md = xp.maximum(chisq_md, 0.5 * float(self.n_loss_modes))
        # Cap per-sample ratio so a single outlier cannot blow up Adam steps
        # (common with lr=1e-2 on the LINNA χ²-ratio loss).
        ratio = xp.minimum(chisq_mnn / chisq_md, 1.0e4)
        return xp.mean(ratio)

    def train(self,
              training_parameters: Dict[str, np.ndarray],
              training_features: np.ndarray,
              filename_saved_model: str,
              validation_split: float = 0.1,
              learning_rates: List[float] = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6],
              batch_sizes: List[int] = [1024, 1024, 1024, 1024, 1024],
              gradient_accumulation_steps: List[int] = [1, 1, 1, 1, 1],
              patience_values: List[int] = [100, 100, 100, 100, 100],
              max_epochs: List[int] = [1000, 1000, 1000, 1000, 1000]) -> None:
        """Train the neural network with cooling schedule and early stopping.

        This method implements a comprehensive training procedure with:
        - Multiple learning rate stages, sharing one Adam optimizer state
        - Early stopping based on validation loss, keeping the best weights
        - Automatic model saving
        - Detailed progress tracking

        Args:
            training_parameters: Dictionary of training parameters
            training_features: Training target features
            filename_saved_model: Base filename for saving model
            validation_split: Fraction of data to use for validation
            learning_rates: Learning rates for each training stage
            batch_sizes: Batch sizes for each training stage
            gradient_accumulation_steps: Gradient accumulation steps (not currently used)
            patience_values: Early stopping patience for each stage
            max_epochs: Maximum epochs for each training stage
        """
        import_jax()
        import jax
        import jax.numpy as jnp
        import optax

        # Validate input arguments
        arg_lengths = [len(learning_rates), len(batch_sizes), len(gradient_accumulation_steps),
                      len(patience_values), len(max_epochs)]
        if not all(length == arg_lengths[0] for length in arg_lengths):
            raise ValueError("All training parameter lists must have the same length")

        # Log training start information
        if self.verbose:
            logger.info(f"Starting training with {int(100*validation_split)}% validation split")
            logger.info(f"Training stages: {len(learning_rates)}")
            logger.info(f"Learning rates: {learning_rates}")
            logger.info(f"Batch sizes: {batch_sizes}")
            logger.info(f"Patience values: {patience_values}")
            logger.info(f"Max epochs: {max_epochs}")

        # Convert parameters dictionary to array and compute the network's
        # own normalization from the training set
        training_parameters_arr = self.dict_to_ordered_arr_np(training_parameters)
        self.parameters_mean_ = np.mean(training_parameters_arr, axis=0)
        self.parameters_std_ = np.std(training_parameters_arr, axis=0)
        self.features_mean_ = np.mean(training_features, axis=0)
        self.features_std_ = np.std(training_features, axis=0)

        X_all = np.asarray(training_parameters_arr, dtype=DTYPE)
        Y_all = np.asarray(training_features, dtype=DTYPE)
        n_samples = X_all.shape[0]
        n_validation = int(n_samples * validation_split)
        n_training = n_samples - n_validation

        def loss_fn(params, x, y):
            return self._loss(params, x, y, jnp)

        # Adam with Keras's default epsilon. Gradients are clipped because the
        # LINNA χ²-ratio loss can spike and destroy weights at high learning rates.
        optimizer = optax.chain(
            optax.clip_by_global_norm(5.0),
            optax.inject_hyperparams(optax.adam)(learning_rate=learning_rates[0], eps=1e-7),
        )

        @jax.jit
        def train_step(params, opt_state, x, y):
            loss, grads = jax.value_and_grad(loss_fn)(params, x, y)
            updates, opt_state = optimizer.update(grads, opt_state, params)
            return optax.apply_updates(params, updates), opt_state, loss

        validation_loss = jax.jit(loss_fn)

        params = jax.tree_util.tree_map(jnp.asarray, self.params)
        opt_state = optimizer.init(params)
        best_params = params
        diagnostics = {}

        # Training loop with cooling schedule
        for stage in range(len(learning_rates)):
            logger.info(f"Training stage {stage + 1}/{len(learning_rates)}: "
                       f"lr={learning_rates[stage]}, batch_size={batch_sizes[stage]}")

            # Set learning rate, keeping the Adam moment estimates
            opt_state[1].hyperparams["learning_rate"] = jnp.asarray(learning_rates[stage])

            # Create random training/validation split
            indices = np.random.permutation(n_samples)
            train_indices = indices[:n_training]
            val_x = X_all[indices[n_training:]]
            val_y = Y_all[indices[n_training:]]
            batch_size = int(batch_sizes[stage])

            # Initialize tracking variables
            best_val_loss = np.inf
            patience_counter = 0
            stage_diagnostics = {
                'epochs': [],
                'training_loss': [],
                'validation_loss': []
            }

            # Training epochs
            for epoch in range(max_epochs[stage]):
                # Training steps over shuffled batches
                order = np.random.permutation(train_indices)
                epoch_train_losses = []
                for start in range(0, n_training, batch_size):
                    batch = order[start:start + batch_size]
                    params, opt_state, batch_loss = train_step(
                        params, opt_state, X_all[batch], Y_all[batch]
                    )
                    epoch_train_losses.append(batch_loss)

                avg_train_loss = float(np.mean(jnp.stack(epoch_train_losses)))

                # Validation step
                val_loss = float(validation_loss(params, val_x, val_y))

                # Record diagnostics
                stage_diagnostics['epochs'].append(epoch)
                stage_diagnostics['training_loss'].append(avg_train_loss)
                stage_diagnostics['validation_loss'].append(val_loss)

                # Early stopping check: keep the best weights so far
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_params = params
                else:
                    patience_counter += 1

                # Log progress every 10 epochs
                if epoch % 10 == 0 or patience_counter >= patience_values[stage]:
                    logger.info(f"Epoch {epoch}: train_loss={avg_train_loss:.6f}, "
                              f"val_loss={val_loss:.6f}, best_val={best_val_loss:.6f}")

                # Early stopping
                if patience_counter >= patience_values[stage]:
                    logger.info(f"Early stopping at epoch {epoch} (patience={patience_values[stage]})")
                    break

            # Roll back to best validation weights (critical if loss exploded).
            params = best_params
            restored_val = float(validation_loss(params, val_x, val_y))
            diagnostics[f'learning_cycle_{stage}'] = stage_diagnostics
            logger.info(
                f"Stage {stage + 1} completed. Best validation loss: {best_val_loss:.6f} "
                f"(restored weights → val_loss={restored_val:.6f})"
            )

        self.params = tree_map(np.asarray, jax.device_get(best_params))
        self.save(filename_saved_model, diagnostics)
        logger.info(f"Training completed. Final model saved to {filename_saved_model}")

        # Print model summary
        if self.verbose:
            self.summary()

    def save(self, filename: str, diagnostics: Dict[str, Any]) -> None:
        """Save model parameters and diagnostics.

        Args:
            filename: Base filename for saving (without extension)
            diagnostics: Training diagnostics to save
        """
        save_dict = {
            "format_version": NETWORK_FORMAT_VERSION,
            "architecture_type": self.architecture_type,
            "diagnostics": diagnostics,
            "parameters_mean": np.asarray(self.parameters_mean_),
            "parameters_std": np.asarray(self.parameters_std_),
            "features_mean": np.asarray(self.features_mean_),
            "features_std": np.asarray(self.features_std_),
            "parameters": self.parameters,
            "modes": self.modes,
            "loss_function": self.loss_function,
            "n_hidden": list(getattr(self, 'n_hidden', [])),
            "weights": self.params,
        }
        save_dict.update(self._architecture_save_entries())

        # Save main model file
        np.savez_compressed(filename + ".npz", **save_dict)
        logger.info(f"Model saved to {filename}.npz")

    def _architecture_save_entries(self) -> Dict[str, Any]:
        """Architecture-specific entries for the saved model; none for the MLP."""
        return {}

    def restore(self, filename: str) -> None:
        """Load pre-trained model from file.

        Args:
            filename: Filename to load from (with or without .npz extension)
        """
        # Handle filename with or without extension
        if not filename.endswith('.npz'):
            filename += '.npz'

        if not os.path.exists(filename):
            raise FileNotFoundError(f"Model file not found: {filename}")

        with np.load(filename, allow_pickle=True) as data:
            version = int(data["format_version"]) if "format_version" in data else 1
            if version != NETWORK_FORMAT_VERSION:
                raise ValueError(
                    f"{filename} was saved by a different version of ROSE "
                    f"(network format {version}, expected {NETWORK_FORMAT_VERSION}). "
                    "Networks saved by the TensorFlow versions of ROSE cannot "
                    "be loaded; train the emulator again."
                )
            # Restore basic attributes
            self.architecture_type = str(data["architecture_type"])
            if network_class(self.architecture_type) is not type(self):
                raise ValueError(
                    f"{filename} holds a {self.architecture_type} network; "
                    "restore it with load_network()"
                )
            self.loss_function = str(data["loss_function"])
            self.parameters_mean_ = np.array(data["parameters_mean"])
            self.parameters_std_ = np.array(data["parameters_std"])
            self.features_mean_ = np.array(data["features_mean"])
            self.features_std_ = np.array(data["features_std"])

            # Restore model-specific attributes
            if "parameters" in data:
                self.parameters = list(data["parameters"])
                self.n_parameters = len(self.parameters)
            if "modes" in data:
                self.modes = list(data["modes"])
                self.n_modes = len(self.modes)
            if "n_hidden" in data:
                self.n_hidden = [int(n) for n in data["n_hidden"]]

            if "weights" not in data:
                raise ValueError(f"No weights found in saved model {filename}")
            self.params = tree_map(lambda a: np.asarray(a, dtype=DTYPE),
                                   data["weights"].item())
            self._restore_architecture(data)

        logger.info(f"Model restored from {filename} with architecture: {self.architecture_type}")

    def _restore_architecture(self, data: Any) -> None:
        """Read architecture-specific entries of a saved model; none for the MLP."""
        pass

    def summary(self) -> None:
        """Print detailed model summary."""
        print("\n" + "="*60)
        print(f" CosmoPower Model Summary ({self.architecture_type})")
        print("="*60)

        self._print_architecture_summary()

        print("="*60 + "\n")

    def _print_architecture_summary(self) -> None:
        """Print MLP-specific summary."""
        print(f"{'Layer (type)':<25} {'Output Shape':<15} {'Param #':<10}")
        print("-" * 50)
        self._print_dense_layers(0)

    def _print_dense_layers(self, total_params: int) -> None:
        """Print the dense layers and the parameter totals."""
        input_dim = self.architecture[0]
        for i in range(self.n_layers):
            output_dim = self.architecture[i + 1]

            # Weight and bias parameters
            layer_params = input_dim * output_dim + output_dim
            total_params += layer_params

            print(f"Dense_{i:<20} ({output_dim:>3},){'':<10} {layer_params:>10}")

            # Activation parameters (for hidden layers)
            if i < self.n_layers - 1:
                activation_params = 2 * output_dim  # alphas + betas
                total_params += activation_params
                print(f"Activation_{i:<15} ({output_dim:>3},){'':<10} {activation_params:>10}")

            input_dim = output_dim

        print("-" * 50)
        print(f"Total params: {total_params:,}")
        print(f"Trainable params: {total_params:,}")
        print("Non-trainable params: 0")



def network_class(architecture_type: str) -> type:
    """The network class for an ``nn_model`` name.

    The 3x2pt architectures live in ``three_by_two`` and are only imported
    when asked for.
    """
    if architecture_type == "MLP":
        return CosmoPowerNN
    from .three_by_two import networks
    if architecture_type == "EmbMLP":
        return networks.EmbMLPNN
    if architecture_type in networks.SHARED_TRUNK_ARCHITECTURES:
        return networks.SharedTrunkNN
    raise ValueError(f"Unknown architecture type: {architecture_type}")


def load_network(filename: str) -> CosmoPowerNN:
    """Restore a saved network, using the class its file asks for."""
    npz = filename if filename.endswith(".npz") else filename + ".npz"
    if not os.path.exists(npz):
        raise FileNotFoundError(f"Model file not found: {npz}")
    with np.load(npz, allow_pickle=True) as data:
        architecture_type = str(data["architecture_type"])
    cls = network_class(architecture_type)
    return cls(restore=True, restore_filename=filename)


class NNEmulator:
    """CosmoSIS-compatible emulator wrapper for neural network models.
    
    This class provides a high-level interface for training and using
    neural network emulators in CosmoSIS. It handles data preprocessing,
    model training, and prediction with various transformation options.
    
    Args:
        model_parameters: List of parameter names
        modes: Output modes/features
        nn_model: Neural network architecture ('MLP', 'EmbMLP', 'SharedTrunkMLP'
            or 'SharedTrunkEmbMLP')
        iteration: Current training iteration (for naming)
        data_transformation: Data transformation type
            ('log_norm', 'norm', 'signed_log_norm', 'weighted_norm',
             'weighted_median_norm', 'PCA', 'PCA_per_bin')
        n_pca: Number of PCA components (global PCA, or per bin-pair for PCA_per_bin)
        datavector: Reference data vector for weighted training / weighted transforms
        inv_cov: Inverse covariance matrix (used to build ``data_cov`` / ``cov_sigma``
            for weighted transforms, and for cov-weighted loss)
    """
    
    def __init__(self,
                 model_parameters: List[str],
                 modes: Union[List[str], np.ndarray],
                 nn_model: str = 'MLP',
                 loss_function: str = "standard",
                 iteration: int = 1,
                 data_transformation: str = 'log_norm',
                 n_pca: int = 64,
                 datavector: Optional[np.ndarray] = None,
                 inv_cov: Optional[np.ndarray] = None,
                 amplitude_prefactor: Union[bool, str] = False,
                 embedding_dim: int = 4,
                 head_n_hidden: Optional[List[int]] = None,
                 trunk_skip_connection: bool = True,
                 trunk_params: Optional[List[str]] = None):
        
        self.trained = False
        # When True, parameters passed to predict()/compute_gradients() that are
        # not part of this emulator's training data are silently ignored instead
        # of raising. Used when a pre-trained emulator is combined into a larger
        # pipeline that varies extra parameters it does not depend on.
        self.ignore_extra_params = False
        self.model_parameters = model_parameters
        self.modes = modes
        self.data_transformation = data_transformation
        self.datavector = datavector
        self.data_inv_cov = inv_cov
        # Covariance and per-mode σ = sqrt(diag(C)) for weighted_* transforms.
        self.data_cov = None
        self.cov_sigma = None
        if inv_cov is not None:
            inv = np.atleast_2d(np.asarray(inv_cov, dtype=float))
            self.data_cov = np.linalg.inv(inv)
            self.cov_sigma = np.maximum(np.sqrt(np.diag(self.data_cov)), 1e-30)
        self.n_pca = n_pca
        self.nn_model = nn_model
        self.embedding_dim = int(embedding_dim)
        self.head_n_hidden = list(head_n_hidden) if head_n_hidden else []
        self.trunk_skip_connection = bool(trunk_skip_connection)
        self.trunk_params = list(trunk_params) if trunk_params else None
        self.loss_function = loss_function
        self.iteration = iteration
        self.amplitude_prefactor_enabled = parse_bool_flag(
            amplitude_prefactor, "amplitude_prefactor"
        )
        # A three_by_two.amplitude_prefactor.BlockAmplitudePrefactor when enabled
        self.amplitude_prefactor: Optional[Any] = None
        # Metadata / probe list for PCA_per_bin (and name inference ≤3.19)
        self.vector_metadata: Optional[Dict[str, Any]] = None
        self.amplitude_prefactor_spectra: Optional[Any] = None
        
        # Initialize transformation attributes
        self.pca_transform_matrix = None
        self.pca_blocks: Optional[List[Dict[str, Any]]] = None
        self.y_mean = None
        self.y_std = None
        self.features_mean = None
        self.features_std = None
        self.X_mean = None
        self.X_std = None
        
        logger.info(
            f"NNEmulator initialized with {data_transformation} transformation"
            + (", amplitude_prefactor=T" if self.amplitude_prefactor_enabled else "")
        )

    def configure_amplitude_prefactor(
        self,
        metadata: Optional[Dict[str, Any]],
        spectra: Optional[Any] = None,
    ) -> None:
        """Build the block-wise 3x2pt amplitude prefactor from vector metadata."""
        if metadata is not None:
            self.vector_metadata = metadata
        if spectra is not None:
            self.amplitude_prefactor_spectra = spectra
        if not self.amplitude_prefactor_enabled:
            self.amplitude_prefactor = None
            return
        if not metadata:
            raise ValueError(
                "amplitude_prefactor=T but no fiducial vector metadata is available."
            )
        from .three_by_two.amplitude_prefactor import BlockAmplitudePrefactor

        self.amplitude_prefactor = BlockAmplitudePrefactor.from_metadata(
            metadata, self.model_parameters, spectra=spectra
        )

    def configure_bin_pair_pca(
        self,
        metadata: Optional[Dict[str, Any]],
        spectra: Optional[Any] = None,
    ) -> None:
        """Attach vector metadata needed by ``PCA_per_bin`` transforms."""
        if not metadata:
            raise ValueError(
                "data_transformation=PCA_per_bin requires fiducial vector metadata "
                "(name/bin1/bin2, or angle+bin1+bin2 for name inference)."
            )
        self.vector_metadata = metadata
        if spectra is not None:
            self.amplitude_prefactor_spectra = spectra

    @staticmethod
    def _is_pca_family(data_transformation: str) -> bool:
        return data_transformation in ("PCA", "PCA_per_bin")

    @staticmethod
    def _is_weighted_norm_family(data_transformation: str) -> bool:
        return data_transformation in ("weighted_norm", "weighted_median_norm")

    def transform(self, model_datavector: np.ndarray) -> np.ndarray:
        """Transform data vector for neural network training.
        
        Args:
            model_datavector: Raw data vector to transform
            
        Returns:
            Transformed data vector ready for training
        """
        if self.data_transformation == 'log_norm':
            return self._log_norm_transform(model_datavector)
        elif self.data_transformation == 'signed_log_norm':
            return self._signed_log_norm_transform(model_datavector)
        elif self.data_transformation == 'norm':
            return self._norm_transform(model_datavector)
        elif self.data_transformation == 'weighted_norm':
            return self._weighted_norm_transform(model_datavector)
        elif self.data_transformation == 'weighted_median_norm':
            return self._weighted_median_norm_transform(model_datavector)
        elif self.data_transformation == 'PCA':
            return self._pca_transform(model_datavector)
        elif self.data_transformation == 'PCA_per_bin':
            from .three_by_two.pca_per_bin import pca_per_bin_transform
            return pca_per_bin_transform(self, model_datavector)
        else:
            raise ValueError(f"Unknown data transformation: {self.data_transformation}")

    def _log_norm_transform(self, data: np.ndarray) -> np.ndarray:
        """Apply log-normalization transformation."""
        # Handle potential zeros or negative values
        data_safe = np.maximum(data, 1e-30)
        y = np.log10(data_safe)
        
        self.y_mean = np.mean(y, axis=0)
        self.y_std = np.std(y, axis=0)
        
        # Avoid division by zero
        self.y_std = np.maximum(self.y_std, 1e-10)
              
        return (y - self.y_mean) / self.y_std

    def _signed_log_norm_transform(self, data: np.ndarray) -> np.ndarray:
        """Apply signed log-normalization transformation."""
        # Handle potential zeros or negative values
        y = np.sign(data) * np.log10(np.abs(data)/s + 1.)
        
        self.y_mean = np.mean(y, axis=0)
        self.y_std = np.std(y, axis=0)
        
        # Avoid division by zero
        self.y_std = np.maximum(self.y_std, 1e-10)
          
        return (y - self.y_mean) / self.y_std

        
    def _norm_transform(self, data: np.ndarray) -> np.ndarray:
        """Apply standard normalization transformation."""
        self.y_mean = np.mean(data, axis=0)
        self.y_std = np.std(data, axis=0)
        
        # Avoid division by zero
        self.y_std = np.maximum(self.y_std, 1e-10)
               
        return (data - self.y_mean) / self.y_std

    def _weighted_norm_transform(self, data: np.ndarray) -> np.ndarray:
        """Rescale by data σ, then z-score (mean/std).

        Uses ``cov_sigma = sqrt(diag(C))`` with ``C = inv(inv_cov)``.
        """
        if self.cov_sigma is None:
            raise ValueError(
                "data_transformation='weighted_norm' requires inv_cov "
                "(to build per-mode data σ)"
            )
        weighted_data = data / self.cov_sigma
        self.y_mean = np.mean(weighted_data, axis=0)
        self.y_std = np.maximum(np.std(weighted_data, axis=0), 1e-10)
        return (weighted_data - self.y_mean) / self.y_std

    def _weighted_median_norm_transform(self, data: np.ndarray) -> np.ndarray:
        """Rescale by data σ, then robust median / MAD normalization.

        Uses ``cov_sigma = sqrt(diag(C))`` with ``C = inv(inv_cov)``.
        """
        if self.cov_sigma is None:
            raise ValueError(
                "data_transformation='weighted_median_norm' requires inv_cov "
                "(to build per-mode data σ)"
            )
        weighted_data = data / self.cov_sigma
        self.y_mean = np.median(weighted_data, axis=0)
        self.y_std = np.maximum(
            scipy.stats.median_abs_deviation(weighted_data, axis=0), 1e-10
        )
        return (weighted_data - self.y_mean) / self.y_std

    def _pca_transform(self, data: np.ndarray) -> np.ndarray:
        """Apply global PCA transformation."""
        # Normalize first
        y_mean = np.mean(data, axis=0)
        y_std = np.std(data, axis=0)
        y_std = np.maximum(y_std, 1e-10)
        normalized_data = (data - y_mean) / y_std
        
        # Apply PCA
        pca = IncrementalPCA(n_components=self.n_pca)
        pca.fit(normalized_data)
        
        # Store transformation matrix and parameters
        self.pca_transform_matrix = pca.components_
        self.pca_blocks = None
        self.features_mean = y_mean
        self.features_std = y_std
        
        # Transform data
        pca_data = pca.transform(normalized_data)
        
        # Standardize PCA coefficients (CosmoPower PCAplusNN convention).
        # Equalizes loss weight across components; leading PCs otherwise dominate.
        self.y_mean = np.mean(pca_data, axis=0)
        self.y_std = np.std(pca_data, axis=0)
        self.y_std = np.maximum(self.y_std, 1e-10)
        
        return (pca_data - self.y_mean) / self.y_std

    def _linna_feature_space_loss_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        """Build ``d`` and ``C^{-1}`` in NN feature space (LINNA ``Auxilleryfunc``).

        LINNA transforms physical ``y`` by ``y/σ`` then z-score / median–MAD, and
        applies the same Jacobians to ``C`` before inverting. The training loss
        then compares NN outputs to targets in that feature space
        (see ``linna.util.Auxilleryfunc``).
        """
        if self.datavector is None or self.data_inv_cov is None:
            raise ValueError(
                "weighted_w_cov requires datavector and inv_cov on NNEmulator"
            )
        if self.y_mean is None or self.y_std is None:
            raise ValueError(
                "weighted_w_cov requires y_mean/y_std from data_transformation"
            )
        d = np.atleast_1d(np.asarray(self.datavector, dtype=np.float64))
        ic = np.atleast_2d(np.asarray(self.data_inv_cov, dtype=np.float64))
        y_mean = np.atleast_1d(np.asarray(self.y_mean, dtype=np.float64))
        y_std = np.maximum(
            np.atleast_1d(np.asarray(self.y_std, dtype=np.float64)), 1e-30
        )
        n = d.shape[0]
        if y_mean.shape[0] != n or y_std.shape[0] != n or ic.shape != (n, n):
            raise ValueError(
                "datavector / inv_cov / y_mean / y_std shape mismatch for "
                f"weighted_w_cov: d={d.shape}, inv={ic.shape}, "
                f"y_mean={y_mean.shape}, y_std={y_std.shape}"
            )

        if self._is_weighted_norm_family(self.data_transformation):
            # Feature: ((y/σ) - μ) / s ; C_f^{-1} = diag(s σ) C^{-1} diag(s σ)
            if self.cov_sigma is None:
                raise ValueError(
                    f"{self.data_transformation} + weighted_w_cov requires cov_sigma"
                )
            sigma = np.maximum(
                np.atleast_1d(np.asarray(self.cov_sigma, dtype=np.float64)), 1e-30
            )
            if sigma.shape[0] != n:
                raise ValueError(
                    f"cov_sigma length {sigma.shape[0]} != datavector {n}"
                )
            d_feat = (d / sigma - y_mean) / y_std
            scale = y_std * sigma
        elif self.data_transformation == "norm":
            # Feature: (y - μ) / s ; C_f^{-1} = diag(s) C^{-1} diag(s)
            d_feat = (d - y_mean) / y_std
            scale = y_std
        else:
            raise ValueError(
                "loss_function='weighted_w_cov' currently supports "
                "data_transformation in "
                "{weighted_norm, weighted_median_norm, norm}; "
                f"got {self.data_transformation!r}. "
                "PCA / PCA_per_bin and amplitude_prefactor=T are not supported "
                "with weighted_w_cov."
            )

        inv_feat = scale[:, None] * ic * scale[None, :]
        return d_feat.astype(np.float64), inv_feat.astype(np.float64)

    def backtransform(self, model_datavector, xp=np):
        """Transform predictions back to original space.

        Args:
            model_datavector: Transformed predictions
            xp: Array module; ``jax.numpy`` to differentiate through this

        Returns:
            Predictions in original data space
        """
        if self.data_transformation == 'log_norm':
            return 10 ** model_datavector
        elif self.data_transformation == 'signed_log_norm':
            return xp.sign(model_datavector) * s * (10.0 ** xp.abs(model_datavector) - 1.)
        elif self.data_transformation == 'norm':
            return model_datavector
        elif self._is_weighted_norm_family(self.data_transformation):
            if self.cov_sigma is None:
                raise RuntimeError(
                    f"{self.data_transformation} backtransform requires cov_sigma"
                )
            return model_datavector * self.cov_sigma
        elif self.data_transformation == 'PCA':
            # Reverse PCA transformation
            pca_reconstructed = model_datavector @ self.pca_transform_matrix
            return pca_reconstructed * self.features_std + self.features_mean
        elif self.data_transformation == 'PCA_per_bin':
            from .three_by_two.pca_per_bin import pca_per_bin_backtransform
            return pca_per_bin_backtransform(self, model_datavector, xp)
        else:
            raise ValueError(f"Unknown data transformation: {self.data_transformation}")

    def train(self,
              X: Dict[str, np.ndarray],
              y: np.ndarray,
              model_filename: str,
              test_split: float = 0.1,
              n_cycles_per_training: int = 5,
              n_hidden: Optional[List[int]] = None,
              learning_rates: Optional[List[float]] = None,
              batch_sizes: Optional[List[int]] = None,
              gradient_accumulation_steps: Optional[List[int]] = None,
              patience_values: Optional[List[int]] = None,
              max_epochs: Optional[List[int]] = None) -> None:
        """Train the neural network emulator.
        
        Args:
            X: Dictionary of input parameters
            y: Target output data
            model_filename: Base filename for saving model
            test_split: Fraction of data for validation
            n_cycles_per_training: Number of training cycles / learning-rate stages
            n_hidden: Hidden-layer widths; defaults to ``[512, 512, 512, 512]``
            learning_rates: Per-stage learning rates; defaults to
                ``[1e-2, 1e-3, ...]`` over ``n_cycles_per_training``
            batch_sizes: Per-stage batch sizes; a single value is broadcast.
                Defaults to ``[32] * n_cycles_per_training``
            gradient_accumulation_steps: Per-stage accumulation steps
            patience_values: Early-stopping patience per stage
            max_epochs: Maximum epochs per stage
        """
        logger.info("Starting emulator training")
        

        # Validate inputs
        if not X or len(X) == 0:
            raise ValueError("Input parameters X cannot be empty")
        if y is None or len(y) == 0:
            raise ValueError("Target data y cannot be empty")
        
        # Check parameter consistency
        param_lengths = [len(X[key]) for key in X.keys()]
        if not all(length == param_lengths[0] for length in param_lengths):
            raise ValueError("All input parameters must have the same length")
        if len(y) != param_lengths[0]:
            raise ValueError("Target data length must match input parameter length")

        if n_hidden is None:
            n_hidden = [512, 512, 512, 512]
        if learning_rates is None:
            learning_rates = [10 ** (-2 - i) for i in range(n_cycles_per_training)]
        if batch_sizes is None:
            batch_sizes = [32] * n_cycles_per_training
        elif len(batch_sizes) == 1:
            batch_sizes = list(batch_sizes) * n_cycles_per_training
        if gradient_accumulation_steps is None:
            gradient_accumulation_steps = [1] * n_cycles_per_training
        if patience_values is None:
            patience_values = [100] * n_cycles_per_training
        if max_epochs is None:
            max_epochs = [1000] * n_cycles_per_training

        schedule_lengths = [
            len(learning_rates), len(batch_sizes), len(gradient_accumulation_steps),
            len(patience_values), len(max_epochs),
        ]
        if not all(length == n_cycles_per_training for length in schedule_lengths):
            raise ValueError(
                f"Training schedule lists must all have length "
                f"n_cycles_per_training={n_cycles_per_training}; "
                f"got learning_rates={len(learning_rates)}, "
                f"batch_sizes={len(batch_sizes)}, "
                f"gradient_accumulation_steps={len(gradient_accumulation_steps)}, "
                f"patience_values={len(patience_values)}, "
                f"max_epochs={len(max_epochs)}"
            )
        
        # Normalize input parameters
        logger.info("Normalizing input parameters")
        self.X_mean = {key: np.mean(X[key], axis=0) for key in X.keys()}
        self.X_std = {key: np.maximum(np.std(X[key], axis=0), 1e-10) for key in X.keys()}
        
        # Optional block-wise amplitude prefactor, then data_transformation
        y_for_transform = y
        if self.amplitude_prefactor is not None:
            if self.loss_function == "weighted_w_cov":
                raise ValueError(
                    "loss_function=weighted_w_cov is incompatible with "
                    "amplitude_prefactor=T (θ-dependent amplitude divide vs "
                    "fixed physical d / C^{-1} in the LINNA feature-space loss). "
                    "Use loss_function=standard or amplitude_prefactor=F."
                )
            logger.info("Applying block-wise 3x2pt amplitude prefactor to training targets")
            y_for_transform = self.amplitude_prefactor.divide(X, y)

        # Transform target data
        logger.info(f"Applying {self.data_transformation} transformation to target data")
        y_train = self.transform(y_for_transform)
        
        # Prepare normalization arrays
        X_mean_arr = np.array([self.X_mean[key] for key in self.model_parameters])
        X_std_arr = np.array([self.X_std[key] for key in self.model_parameters])
        
        # Create neural network
        logger.info(f"Creating {self.nn_model} neural network with n_hidden={n_hidden}")
        if self._is_pca_family(self.data_transformation):
            output_dim = int(y_train.shape[1])
        else:
            output_dim = len(self.modes)

        architecture_options = None
        if self.nn_model != "MLP":
            from .three_by_two.networks import build_architecture_options

            architecture_options = build_architecture_options(
                self.nn_model,
                self.data_transformation,
                self.vector_metadata,
                output_dim,
                self.model_parameters,
                spectra=self.amplitude_prefactor_spectra,
                embedding_dim=self.embedding_dim,
                head_n_hidden=self.head_n_hidden,
                trunk_skip_connection=self.trunk_skip_connection,
                trunk_params=self.trunk_params,
            )

        # LINNA-style cov-weighted loss: feature-space d and C^{-1}.
        loss_data_feat = None
        loss_inv_feat = None
        if self.loss_function == "weighted_w_cov":
            loss_data_feat, loss_inv_feat = self._linna_feature_space_loss_arrays()
            logger.info(
                "weighted_w_cov: LINNA feature-space loss "
                "(n_modes=%d, floor χ²(M,d)=%.1f)",
                loss_data_feat.shape[0],
                0.5 * loss_data_feat.shape[0],
            )

        self.cp_nn = network_class(self.nn_model)(
            parameters=self.model_parameters,
            modes=list(range(output_dim)),
            parameters_mean=X_mean_arr,
            parameters_std=X_std_arr,
            features_mean=self.y_mean,
            features_std=self.y_std,
            n_hidden=n_hidden,
            verbose=True,
            architecture_type=self.nn_model,
            loss_function=self.loss_function,
            loss_data_feat=loss_data_feat,
            loss_inv_feat=loss_inv_feat,
            architecture_options=architecture_options,
        )
        
        # Prepare training data
        X_train = {key: (X[key] - self.X_mean[key]) / self.X_std[key] for key in X.keys()}
        
        
        # Train the model
        self.cp_nn.train(
            training_parameters=X_train,
            training_features=y_train,
            filename_saved_model=model_filename,
            validation_split=test_split,
            learning_rates=learning_rates,
            batch_sizes=batch_sizes,
            gradient_accumulation_steps=gradient_accumulation_steps,
            patience_values=patience_values,
            max_epochs=max_epochs
        )
        
        # Save additional attributes
        self._save_attributes(model_filename)
        
        self.trained = True
        logger.info("Emulator training completed successfully")


    def _save_attributes(self, model_filename: str) -> None:
        """Save additional emulator attributes."""
        save_dict = { "data_transformation": {
            "data_transformation": self.data_transformation,
            "n_pca": self.n_pca,
            "X_mean": self.X_mean,
            "X_std": self.X_std,
            "y_mean": self.y_mean,
            "y_std": self.y_std,
            "features_mean": self.features_mean,
            "features_std": self.features_std,
            "cov_sigma": self.cov_sigma,
            "pca_transform_matrix": self.pca_transform_matrix,
            "pca_blocks": self.pca_blocks,
            "vector_metadata": self.vector_metadata,
            "amplitude_prefactor_spectra": self.amplitude_prefactor_spectra,
            "amplitude_prefactor_enabled": self.amplitude_prefactor_enabled,
            "amplitude_prefactor_state": (
                self.amplitude_prefactor.to_state()
                if self.amplitude_prefactor is not None else None
            ),
            }
        }

        npz_filename = model_filename + ".npz"
        
        # Check if file exists and is not empty
        if os.path.exists(npz_filename) and os.path.getsize(npz_filename) > 0:
            # Load existing data
            existing_data = np.load(npz_filename, allow_pickle=True)
            # Convert to regular dict and merge with new data
            existing_dict = {key: existing_data[key] for key in existing_data.keys()}
            existing_data.close()
            
            # Merge dictionaries (new data takes precedence for overlapping keys)
            merged_dict = {**existing_dict, **save_dict}
            np.savez_compressed(npz_filename, **merged_dict)
            logger.info(f"Emulator attributes merged and saved to {npz_filename}")
        else:
            np.savez_compressed(npz_filename, **save_dict)
            logger.info(f"Emulator attributes saved to {npz_filename}")


    def load(self, filename: str) -> None:
        """Load pre-trained emulator from file.
        
        Args:
            filename: Base filename to load from
        """

        logger.info(f"Loading pre-trained emulator from {filename}")
        
        # Load neural network
        self.cp_nn = load_network(filename)
        # The saved model, not the constructor default, defines the architecture.
        self.nn_model = self.cp_nn.architecture_type
        self.embedding_dim = int(getattr(self.cp_nn, "embedding_dim", self.embedding_dim))
        self.head_n_hidden = list(getattr(self.cp_nn, "head_n_hidden", []) or [])
        self.trunk_skip_connection = bool(
            getattr(self.cp_nn, "trunk_skip_connection", self.trunk_skip_connection)
        )
        
        # Load additional attributes
        npz_filename = filename + ".npz"
        with np.load(npz_filename, allow_pickle=True) as data:
            data_transformation = data["data_transformation"].item()
            self.data_transformation = data_transformation["data_transformation"]
            if "n_pca" in data_transformation and data_transformation["n_pca"] is not None:
                self.n_pca = int(data_transformation["n_pca"])
            self.X_mean = data_transformation["X_mean"]
            self.X_std = data_transformation["X_std"]
            self.y_mean = data_transformation["y_mean"]
            self.y_std = data_transformation["y_std"]
            self.features_mean = data_transformation["features_mean"]
            self.features_std = data_transformation["features_std"]
            self.cov_sigma = data_transformation.get("cov_sigma")
            self.pca_transform_matrix = data_transformation["pca_transform_matrix"]
            self.pca_blocks = data_transformation.get("pca_blocks")
            self.vector_metadata = data_transformation.get("vector_metadata")
            self.amplitude_prefactor_spectra = data_transformation.get(
                "amplitude_prefactor_spectra"
            )
            self.amplitude_prefactor_enabled = bool(
                data_transformation.get("amplitude_prefactor_enabled", False)
            )
            amp_state = data_transformation.get("amplitude_prefactor_state")
            if self.amplitude_prefactor_enabled and amp_state is not None:
                from .three_by_two.amplitude_prefactor import BlockAmplitudePrefactor

                self.amplitude_prefactor = BlockAmplitudePrefactor.from_state(amp_state)
            else:
                self.amplitude_prefactor = None
            if (
                self._is_weighted_norm_family(str(self.data_transformation))
                and self.cov_sigma is None
            ):
                raise ValueError(
                    f"Loaded emulator uses data_transformation="
                    f"{self.data_transformation!r} but cov_sigma is missing. "
                    "Retrain with a current ROSE that saves cov_sigma."
                )
        
        self.trained = True
        logger.info("Emulator loaded successfully")
            

    def save_to(self, filename: str) -> None:
        """Save current emulator state to filename so workers can load it from disk.
        
        Used when running with a pool (e.g. Nautilus) and the model may not have been
        written to this path yet (e.g. save_output is not 'all'). Call this before
        passing the path to worker processes.
        
        Args:
            filename: Base filename to save to (no .npz extension).
        """
        if not self.trained or not hasattr(self, 'cp_nn'):
            raise RuntimeError("Emulator must be trained before saving")
        self.cp_nn.save(filename, {})
        self._save_attributes(filename)
        logger.info(f"Emulator saved to {filename} for worker processes")

    def predict(self, X: Dict[str, Union[float, np.ndarray]]) -> np.ndarray:
        """Make predictions using the trained emulator.
        
        Args:
            X: Dictionary of input parameters
            
        Returns:
            Predicted output in original data space
        """
        if not self.trained:
            raise RuntimeError("Emulator must be trained before making predictions")
        

        # Normalize input parameters
        X_norm_dict = {}
        for key in X.keys():
            if key not in self.X_mean:
                if self.ignore_extra_params:
                    continue
                raise KeyError(f"Parameter {key} not found in training data")
            
            # Handle scalar inputs - ensure consistent array format
            x_val = X[key]
            if np.isscalar(x_val):
                x_val = np.array([x_val])
            elif isinstance(x_val, (list, tuple)):
                x_val = np.array(x_val)
            
            # Normalize and format for neural network
            x_norm = (x_val - self.X_mean[key]) / self.X_std[key]
            X_norm_dict[key] = x_norm
        
        # Get predictions from neural network
        y_pred = self.cp_nn.predictions_np(X_norm_dict)
        
        # Denormalize predictions
        y_pred = y_pred * self.y_std + self.y_mean
        
        # Apply inverse transformation
        y_pred = self.backtransform(y_pred)

        # Undo block-wise amplitude prefactor
        if self.amplitude_prefactor is not None:
            y_pred = self.amplitude_prefactor.multiply(X, y_pred)

        return y_pred

    def predict_vector(self, params, param_names: List[str], xp=np):
        """Predict the theory vector for one parameter vector.

        The same calculation as :meth:`predict`, but ``params`` is a 1D array
        whose entries are named by ``param_names`` (it may hold parameters
        the emulator does not use). With ``xp=jax.numpy`` the result can be
        differentiated; this is what the NUTS sampler uses.
        """
        if not self.trained:
            raise RuntimeError("Emulator must be trained before making predictions")
        missing = [p for p in self.model_parameters if p not in param_names]
        if missing:
            raise ValueError(f"Emulator parameters not supplied: {missing}")
        index = np.array([param_names.index(p) for p in self.model_parameters])
        X_mean = np.array([self.X_mean[key] for key in self.model_parameters])
        X_std = np.array([self.X_std[key] for key in self.model_parameters])
        x = (params[index] - X_mean) / X_std
        y_pred = self.cp_nn.forward(x[None, :], xp=xp)[0]
        y_pred = y_pred * self.y_std + self.y_mean
        y_pred = self.backtransform(y_pred, xp)
        if self.amplitude_prefactor is not None:
            name_index = {p: i for i, p in enumerate(param_names)}
            y_pred = y_pred * self.amplitude_prefactor.factors_vector(
                params, name_index, xp
            )
        return y_pred

    def summary(self) -> None:
        """Print emulator summary."""
        print("\n" + "="*60)
        print(" NNEmulator Summary")
        print("="*60)
        print(f"Parameters: {len(self.model_parameters)}")
        print(f"Parameter names: {self.model_parameters}")
        print(f"Output modes: {len(self.modes)}")
        print(f"Architecture: {self.nn_model}")
        print(f"Data transformation: {self.data_transformation}")
        if self.data_transformation == 'PCA':
            print(f"PCA components: {self.n_pca}")
        elif self.data_transformation == 'PCA_per_bin':
            n_blocks = len(self.pca_blocks) if self.pca_blocks else 0
            n_coeff = int(self.y_mean.shape[0]) if self.y_mean is not None else 0
            print(f"PCA per bin-pair: n_pca_per_bin={self.n_pca}, "
                  f"blocks={n_blocks}, total_coeffs={n_coeff}")
        print(f"Trained: {self.trained}")
        
        if self.trained and hasattr(self, 'cp_nn'):
            print("\nUnderlying Neural Network:")
            self.cp_nn.summary()
        
        print("="*60 + "\n")
