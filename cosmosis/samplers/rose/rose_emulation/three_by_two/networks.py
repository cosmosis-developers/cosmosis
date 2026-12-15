"""
Neural network architectures that use the tomographic structure of a 3x2pt
data vector.

``EmbMLPNN`` (``nn_model = EmbMLP``) predicts one bin pair's ell nodes at a
time from the parameters plus learned bin-pair embeddings.

``SharedTrunkNN`` (``nn_model = SharedTrunkMLP`` / ``SharedTrunkEmbMLP``) runs
one cosmology trunk shared by all probes, then one head per probe; the Emb
variant also makes each head predict one bin pair at a time.

Both extend the plain MLP in :class:`..nn_emulator.CosmoPowerNN` by
overriding its architecture hooks.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf

from ..nn_emulator import CosmoPowerNN

logger = logging.getLogger(__name__)

SHARED_TRUNK_ARCHITECTURES = ("SharedTrunkMLP", "SharedTrunkEmbMLP")


def build_architecture_options(
    nn_model: str,
    data_transformation: str,
    vector_metadata: Optional[Dict[str, Any]],
    output_dim: int,
    model_parameters: List[str],
    spectra: Optional[Any],
    embedding_dim: int,
    head_n_hidden: List[int],
    trunk_skip_connection: bool,
    trunk_params: Optional[List[str]],
) -> Dict[str, Any]:
    """Work out the extra network options for a 3x2pt architecture.

    Returns the keyword arguments for the network class's
    ``_configure_architecture`` method.
    """
    from .bin_embedding import build_bin_pair_spec
    from .shared_trunk import build_shared_trunk_spec

    is_pca = data_transformation in ("PCA", "PCA_per_bin")
    if nn_model == "EmbMLP":
        if is_pca:
            raise ValueError(
                "nn_model=EmbMLP is incompatible with "
                f"data_transformation={data_transformation!r}: the "
                "network predicts one bin pair's ell nodes at a time, but "
                "PCA coefficients have no bin-pair structure. Use "
                "weighted_norm / weighted_median_norm / norm / log_norm."
            )
        return {
            "bin_pair_spec": build_bin_pair_spec(
                vector_metadata, output_dim, spectra=spectra
            ),
            "embedding_dim": embedding_dim,
        }

    if nn_model in SHARED_TRUNK_ARCHITECTURES:
        if is_pca:
            raise ValueError(
                f"nn_model={nn_model} is incompatible with "
                f"data_transformation={data_transformation!r}: each "
                "head predicts one probe's modes, but PCA coefficients "
                "mix probes and have no per-probe structure. Use "
                "weighted_norm / weighted_median_norm / norm / log_norm."
            )
        return {
            "shared_trunk_spec": build_shared_trunk_spec(
                vector_metadata,
                output_dim,
                model_parameters,
                spectra=spectra,
                trunk_params=trunk_params,
                bin_embedding=nn_model == "SharedTrunkEmbMLP",
            ),
            "embedding_dim": embedding_dim,
            "head_n_hidden": head_n_hidden,
            "trunk_skip_connection": trunk_skip_connection,
        }

    raise ValueError(f"Unknown 3x2pt architecture type: {nn_model}")


class EmbMLPNN(CosmoPowerNN):
    """Bin-pair-conditioned MLP (``nn_model = EmbMLP``)."""

    def _configure_architecture(
        self,
        bin_pair_spec: Optional[Dict[str, Any]] = None,
        embedding_dim: int = 4,
    ) -> None:
        # restore() overwrites these from the saved model.
        self.bin_pair_spec = bin_pair_spec
        self.embedding_dim = int(embedding_dim)

    def _build_network(self, trainable: bool) -> None:
        """Build the bin-pair-conditioned MLP.

        The trunk maps ``[params | probe emb | slot1 emb | slot2 emb]`` to one
        bin pair's ell nodes, so its output width is the shared ell grid rather
        than the full theory vector. Pair predictions are gathered back into
        flat-vector order in :meth:`_core_tf`.
        """
        if not self.bin_pair_spec:
            raise ValueError(
                "architecture_type='EmbMLP' requires bin_pair_spec "
                "(build it with bin_embedding.build_bin_pair_spec)"
            )
        spec = self.bin_pair_spec
        if int(spec["n_modes"]) != int(self.n_modes):
            raise ValueError(
                f"EmbMLP: bin_pair_spec covers {spec['n_modes']} modes but the "
                f"network declares {self.n_modes}"
            )

        self.n_pairs = int(spec["n_pairs"])
        self.n_ell_grid = int(spec["n_ell_grid"])
        self.slot_rows = tf.constant(
            np.asarray(spec["slot_rows"], dtype=np.int64), dtype=tf.int64
        )
        self.gather_index = tf.constant(
            np.asarray(spec["gather_index"], dtype=np.int64), dtype=tf.int64
        )
        self.n_slots = int(self.slot_rows.shape[1])

        trunk_input = self.n_parameters + self.n_slots * self.embedding_dim
        self.architecture = [trunk_input] + self.n_hidden + [self.n_ell_grid]
        self.n_layers = len(self.architecture) - 1

        self.E = tf.Variable(
            tf.random.normal([int(spec["table_size"]), self.embedding_dim], 0., 1e-1),
            name="bin_embedding",
            trainable=trainable,
        )
        self._create_dense_variables(trainable)

    def _core_tf(self, x: tf.Tensor) -> tf.Tensor:
        """Evaluate every bin pair, then gather back into flat-vector order.

        Pairs are stacked along the batch axis, so all pairs share the trunk
        weights and differ only through their embedding rows.
        """
        batch = tf.shape(x)[0]
        # (n_pairs, n_slots * embedding_dim): fixed for a trained model.
        emb = tf.reshape(
            tf.gather(self.E, self.slot_rows),
            [self.n_pairs, self.n_slots * self.embedding_dim],
        )
        x_pairs = tf.tile(tf.expand_dims(x, 1), [1, self.n_pairs, 1])
        emb_pairs = tf.tile(tf.expand_dims(emb, 0), [batch, 1, 1])
        h = tf.reshape(
            tf.concat([x_pairs, emb_pairs], axis=-1),
            [-1, self.architecture[0]],
        )
        out = self._dense_stack_tf(h)
        out = tf.reshape(out, [batch, self.n_pairs * self.n_ell_grid])
        return tf.gather(out, self.gather_index, axis=1)

    def _core_np(self, x: np.ndarray) -> np.ndarray:
        """NumPy equivalent of :meth:`_core_tf`."""
        spec = self.bin_pair_spec
        slot_rows = np.asarray(spec["slot_rows"], dtype=int)
        gather_index = np.asarray(spec["gather_index"], dtype=int)
        n_pairs = int(spec["n_pairs"])
        n_ell_grid = int(spec["n_ell_grid"])

        batch = x.shape[0]
        emb = self.E_[slot_rows].reshape(n_pairs, -1)
        x_pairs = np.repeat(x[:, None, :], n_pairs, axis=1)
        emb_pairs = np.broadcast_to(emb, (batch, *emb.shape))
        h = np.concatenate([x_pairs, emb_pairs], axis=-1).reshape(batch * n_pairs, -1)
        out = self._dense_stack_np(h).reshape(batch, n_pairs * n_ell_grid)
        return out[:, gather_index]

    def update_emulator_parameters(self) -> None:
        super().update_emulator_parameters()
        self.emulator_parameters["E"] = self.E.numpy()
        self.E_ = self.E.numpy()

    def restore_emulator_parameters(self) -> None:
        if not hasattr(self, "W_") or self.W_ is None:
            logger.warning("No emulator parameter snapshot to restore")
            return
        super().restore_emulator_parameters()
        self.E.assign(self.E_)

    def _architecture_save_entries(self) -> Dict[str, Any]:
        entries = super()._architecture_save_entries()
        entries["weights"]["E"] = self.E_.tolist()
        entries["bin_pair_spec"] = self.bin_pair_spec
        entries["embedding_dim"] = self.embedding_dim
        return entries

    def _restore_architecture(self, data: Any) -> None:
        from .bin_embedding import spec_from_state

        super()._restore_architecture(data)
        weights = data["weights"].item()
        self.E_ = np.array(weights["E"])
        self.bin_pair_spec = spec_from_state(data["bin_pair_spec"])
        self.embedding_dim = int(data["embedding_dim"])

    def _print_architecture_summary(self) -> None:
        emb_params = int(self.bin_pair_spec["table_size"]) * self.embedding_dim
        print(f"{'Layer (type)':<25} {'Output Shape':<15} {'Param #':<10}")
        print("-" * 50)
        print(
            f"{'BinEmbedding':<25} "
            f"({int(self.bin_pair_spec['table_size']):>3},{self.embedding_dim:>3})"
            f"{'':<4} {emb_params:>10}"
        )
        self._print_dense_layers(emb_params)


class SharedTrunkNN(CosmoPowerNN):
    """One cosmology trunk shared by per-probe heads
    (``nn_model = SharedTrunkMLP`` or ``SharedTrunkEmbMLP``)."""

    def _configure_architecture(
        self,
        shared_trunk_spec: Optional[Dict[str, Any]] = None,
        embedding_dim: int = 4,
        head_n_hidden: Optional[List[int]] = None,
        trunk_skip_connection: bool = True,
    ) -> None:
        # restore() overwrites these from the saved model.
        self.embedding_dim = int(embedding_dim)
        self.shared_trunk_spec = shared_trunk_spec
        self.head_n_hidden = list(head_n_hidden) if head_n_hidden else []
        self.trunk_skip_connection = bool(trunk_skip_connection)

    @property
    def _uses_bin_embedding(self) -> bool:
        """True when each head predicts one bin pair's ell nodes at a time."""
        return self.architecture_type == "SharedTrunkEmbMLP"

    def _build_network(self, trainable: bool) -> None:
        """Build one cosmology trunk plus one head per probe.

        The trunk maps the cosmological parameters to a latent ``z`` that every
        probe reuses; each head maps ``[z | cosmo params | that probe's nuisance
        params]`` to that probe's modes. Head outputs are concatenated and
        gathered back into likelihood order in :meth:`_core_tf`.

        For ``SharedTrunkEmbMLP`` the head input also carries two bin-embedding
        rows and the head emits a single bin pair's ell nodes, so every pair of
        a probe shares that head's weights.

        Unlike :meth:`_create_dense_variables`, the trunk activates *every*
        layer: its output is a hidden representation, not a prediction.
        """
        if not self.shared_trunk_spec:
            raise ValueError(
                f"architecture_type='{self.architecture_type}' requires "
                "shared_trunk_spec (build it with "
                "shared_trunk.build_shared_trunk_spec)"
            )
        spec = self.shared_trunk_spec
        if int(spec["n_modes"]) != int(self.n_modes):
            raise ValueError(
                f"{self.architecture_type}: shared_trunk_spec covers "
                f"{spec['n_modes']} modes but the network declares "
                f"{self.n_modes}"
            )
        if self._uses_bin_embedding and "per_probe_pairs" not in spec:
            raise ValueError(
                "architecture_type='SharedTrunkEmbMLP' requires a "
                "shared_trunk_spec built with bin_embedding=True"
            )

        self.probe_names = [str(p) for p in spec["probes"]]
        self.trunk_param_index = tf.constant(
            np.asarray(spec["trunk_param_index"], dtype=np.int64), dtype=tf.int64
        )
        self.head_param_index = [
            tf.constant(np.asarray(idx, dtype=np.int64), dtype=tf.int64)
            for idx in spec["head_param_index"]
        ]
        self.mode_gather_index = tf.constant(
            np.asarray(spec["gather_index"], dtype=np.int64), dtype=tf.int64
        )

        if not self.head_n_hidden:
            # Heads default to the last two trunk widths (or the only one).
            self.head_n_hidden = list(self.n_hidden[-2:])

        n_trunk_in = int(np.asarray(spec["trunk_param_index"]).size)
        self.trunk_architecture = [n_trunk_in] + list(self.n_hidden)
        latent = self.trunk_architecture[-1]
        # The skip connection lets a head see the raw cosmology as well as the
        # latent, so the trunk width does not cap cosmological sensitivity.
        head_shared_in = latent + (n_trunk_in if self.trunk_skip_connection else 0)

        self.trunk_W, self.trunk_b, self.trunk_alphas, self.trunk_betas = (
            self._dense_block_variables(
                self.trunk_architecture, trainable, "trunk", activate_last=True
            )
        )

        if self._uses_bin_embedding:
            pairs = spec["per_probe_pairs"]
            self.head_slot_rows = [
                tf.constant(np.asarray(p["slot_rows"], dtype=np.int64), dtype=tf.int64)
                for p in pairs
            ]
            self.head_n_pairs = [int(p["n_pairs"]) for p in pairs]
            self.head_n_ell_grid = [int(p["n_ell_grid"]) for p in pairs]
            self.n_slots = int(np.asarray(pairs[0]["slot_rows"]).shape[1])
            self.E = tf.Variable(
                tf.random.normal(
                    [int(spec["table_size"]), self.embedding_dim], 0., 1e-1
                ),
                name="bin_embedding",
                trainable=trainable,
            )

        self.head_architectures = []
        self.head_W, self.head_b, self.head_alphas, self.head_betas = [], [], [], []
        for i, probe in enumerate(self.probe_names):
            n_head_params = int(np.asarray(spec["head_param_index"][i]).size)
            if self._uses_bin_embedding:
                head_in = (
                    head_shared_in
                    + n_head_params
                    + self.n_slots * self.embedding_dim
                )
                head_out = self.head_n_ell_grid[i]
            else:
                head_in = head_shared_in + n_head_params
                head_out = int(np.asarray(spec["probe_mode_index"][i]).size)
            widths = [head_in] + list(self.head_n_hidden) + [head_out]
            self.head_architectures.append(widths)
            W, b, alphas, betas = self._dense_block_variables(
                widths, trainable, f"head_{i}", activate_last=False
            )
            self.head_W.append(W)
            self.head_b.append(b)
            self.head_alphas.append(alphas)
            self.head_betas.append(betas)

        logger.info(
            "%s: trunk %s shared by %d head(s) %s",
            self.architecture_type,
            self.trunk_architecture,
            len(self.probe_names),
            {p: w for p, w in zip(self.probe_names, self.head_architectures)},
        )

    def _dense_block_variables(
        self,
        widths: List[int],
        trainable: bool,
        prefix: str,
        activate_last: bool = False,
    ) -> Tuple[List[tf.Variable], List[tf.Variable], List[tf.Variable], List[tf.Variable]]:
        """Allocate weights/biases/activation parameters for one dense block."""
        W, b, alphas, betas = [], [], [], []
        n_layers = len(widths) - 1
        for i in range(n_layers):
            W.append(tf.Variable(
                tf.random.normal([widths[i], widths[i + 1]], 0., 1e-3),
                name=f"{prefix}_W_{i}",
                trainable=trainable,
            ))
            b.append(tf.Variable(
                tf.zeros([widths[i + 1]]),
                name=f"{prefix}_b_{i}",
                trainable=trainable,
            ))
        for i in range(n_layers if activate_last else n_layers - 1):
            alphas.append(tf.Variable(
                tf.random.normal([widths[i + 1]]),
                name=f"{prefix}_alphas_{i}",
                trainable=trainable,
            ))
            betas.append(tf.Variable(
                tf.random.normal([widths[i + 1]]),
                name=f"{prefix}_betas_{i}",
                trainable=trainable,
            ))
        return W, b, alphas, betas

    def _run_dense_block_tf(
        self,
        h: tf.Tensor,
        W: List[tf.Variable],
        b: List[tf.Variable],
        alphas: List[tf.Variable],
        betas: List[tf.Variable],
    ) -> tf.Tensor:
        """Run one dense block; layers past ``len(alphas)`` stay linear."""
        n_activated = len(alphas)
        for i in range(len(W)):
            linear_out = tf.matmul(h, W[i]) + b[i]
            if i < n_activated:
                h = self.activation(linear_out, alphas[i], betas[i])
            else:
                h = linear_out
        return h

    def _core_tf(self, x: tf.Tensor) -> tf.Tensor:
        """Run the shared cosmology trunk, then each probe head.

        Heads write disjoint slices of the theory vector, so their outputs are
        concatenated and gathered back into likelihood order. For
        ``SharedTrunkEmbMLP`` a head's bin pairs are stacked along the batch
        axis, so they all share that head's weights and differ only through
        their embedding rows.
        """
        trunk_in = tf.gather(x, self.trunk_param_index, axis=1)
        z = self._run_dense_block_tf(
            trunk_in, self.trunk_W, self.trunk_b, self.trunk_alphas, self.trunk_betas
        )
        if self.trunk_skip_connection:
            z = tf.concat([z, trunk_in], axis=1)

        batch = tf.shape(x)[0]
        outputs = []
        for i in range(len(self.probe_names)):
            head_in = z
            if int(self.head_param_index[i].shape[0]) > 0:
                head_in = tf.concat(
                    [z, tf.gather(x, self.head_param_index[i], axis=1)], axis=1
                )
            if self._uses_bin_embedding:
                n_pairs = self.head_n_pairs[i]
                n_ell = self.head_n_ell_grid[i]
                # (n_pairs, n_slots * embedding_dim): fixed for a trained model.
                emb = tf.reshape(
                    tf.gather(self.E, self.head_slot_rows[i]),
                    [n_pairs, self.n_slots * self.embedding_dim],
                )
                ctx_pairs = tf.tile(tf.expand_dims(head_in, 1), [1, n_pairs, 1])
                emb_pairs = tf.tile(tf.expand_dims(emb, 0), [batch, 1, 1])
                head_in = tf.reshape(
                    tf.concat([ctx_pairs, emb_pairs], axis=-1),
                    [-1, self.head_architectures[i][0]],
                )
            out = self._run_dense_block_tf(
                head_in,
                self.head_W[i],
                self.head_b[i],
                self.head_alphas[i],
                self.head_betas[i],
            )
            if self._uses_bin_embedding:
                out = tf.reshape(out, [batch, n_pairs * n_ell])
            outputs.append(out)
        out = tf.concat(outputs, axis=1) if len(outputs) > 1 else outputs[0]
        return tf.gather(out, self.mode_gather_index, axis=1)

    def _run_dense_block_np(
        self,
        h: np.ndarray,
        W: List[np.ndarray],
        b: List[np.ndarray],
        alphas: List[np.ndarray],
        betas: List[np.ndarray],
    ) -> np.ndarray:
        """NumPy equivalent of :meth:`_run_dense_block_tf`."""
        n_activated = len(alphas)
        for i in range(len(W)):
            linear_out = np.dot(h, W[i]) + b[i]
            if i < n_activated:
                sigmoid_part = 1.0 / (1.0 + np.exp(-alphas[i] * linear_out))
                h = (betas[i] + (1.0 - betas[i]) * sigmoid_part) * linear_out
            else:
                h = linear_out
        return h

    def _core_np(self, x: np.ndarray) -> np.ndarray:
        """NumPy equivalent of :meth:`_core_tf`."""
        spec = self.shared_trunk_spec
        trunk_idx = np.asarray(spec["trunk_param_index"], dtype=int)
        gather_index = np.asarray(spec["gather_index"], dtype=int)

        trunk_in = x[:, trunk_idx]
        z = self._run_dense_block_np(
            trunk_in,
            self.trunk_W_,
            self.trunk_b_,
            self.trunk_alphas_,
            self.trunk_betas_,
        )
        if self.trunk_skip_connection:
            z = np.concatenate([z, trunk_in], axis=1)

        batch = x.shape[0]
        outputs = []
        for i in range(len(spec["probes"])):
            head_idx = np.asarray(spec["head_param_index"][i], dtype=int)
            head_in = z if head_idx.size == 0 else np.concatenate(
                [z, x[:, head_idx]], axis=1
            )
            if self._uses_bin_embedding:
                pair = spec["per_probe_pairs"][i]
                slot_rows = np.asarray(pair["slot_rows"], dtype=int)
                n_pairs = int(pair["n_pairs"])
                n_ell = int(pair["n_ell_grid"])
                emb = self.E_[slot_rows].reshape(n_pairs, -1)
                ctx_pairs = np.repeat(head_in[:, None, :], n_pairs, axis=1)
                emb_pairs = np.broadcast_to(emb, (batch, *emb.shape))
                head_in = np.concatenate(
                    [ctx_pairs, emb_pairs], axis=-1
                ).reshape(batch * n_pairs, -1)
            out = self._run_dense_block_np(
                head_in,
                self.head_W_[i],
                self.head_b_[i],
                self.head_alphas_[i],
                self.head_betas_[i],
            )
            if self._uses_bin_embedding:
                out = out.reshape(batch, n_pairs * n_ell)
            outputs.append(out)
        out = np.concatenate(outputs, axis=1) if len(outputs) > 1 else outputs[0]
        return out[:, gather_index]

    def update_emulator_parameters(self) -> None:
        self.trunk_W_ = [w.numpy() for w in self.trunk_W]
        self.trunk_b_ = [b.numpy() for b in self.trunk_b]
        self.trunk_alphas_ = [a.numpy() for a in self.trunk_alphas]
        self.trunk_betas_ = [b.numpy() for b in self.trunk_betas]
        self.head_W_ = [[w.numpy() for w in head] for head in self.head_W]
        self.head_b_ = [[b.numpy() for b in head] for head in self.head_b]
        self.head_alphas_ = [[a.numpy() for a in head] for head in self.head_alphas]
        self.head_betas_ = [[b.numpy() for b in head] for head in self.head_betas]
        self.emulator_parameters = {
            "trunk_W": self.trunk_W_,
            "trunk_b": self.trunk_b_,
            "trunk_alphas": self.trunk_alphas_,
            "trunk_betas": self.trunk_betas_,
            "head_W": self.head_W_,
            "head_b": self.head_b_,
            "head_alphas": self.head_alphas_,
            "head_betas": self.head_betas_,
        }
        if self._uses_bin_embedding:
            self.E_ = self.E.numpy()
            self.emulator_parameters["E"] = self.E_

    def restore_emulator_parameters(self) -> None:
        if not hasattr(self, "trunk_W_") or self.trunk_W_ is None:
            logger.warning("No emulator parameter snapshot to restore")
            return
        for i in range(len(self.trunk_W_)):
            self.trunk_W[i].assign(self.trunk_W_[i])
            self.trunk_b[i].assign(self.trunk_b_[i])
        for i in range(len(self.trunk_alphas_)):
            self.trunk_alphas[i].assign(self.trunk_alphas_[i])
            self.trunk_betas[i].assign(self.trunk_betas_[i])
        for h in range(len(self.head_W_)):
            for i in range(len(self.head_W_[h])):
                self.head_W[h][i].assign(self.head_W_[h][i])
                self.head_b[h][i].assign(self.head_b_[h][i])
            for i in range(len(self.head_alphas_[h])):
                self.head_alphas[h][i].assign(self.head_alphas_[h][i])
                self.head_betas[h][i].assign(self.head_betas_[h][i])
        if self._uses_bin_embedding:
            self.E.assign(self.E_)

    def _architecture_save_entries(self) -> Dict[str, Any]:
        entries: Dict[str, Any] = {
            "weights": {
                "trunk_W": [w.tolist() for w in self.trunk_W_],
                "trunk_b": [b.tolist() for b in self.trunk_b_],
                "trunk_alphas": [a.tolist() for a in self.trunk_alphas_],
                "trunk_betas": [b.tolist() for b in self.trunk_betas_],
                "head_W": [[w.tolist() for w in head] for head in self.head_W_],
                "head_b": [[b.tolist() for b in head] for head in self.head_b_],
                "head_alphas": [
                    [a.tolist() for a in head] for head in self.head_alphas_
                ],
                "head_betas": [
                    [b.tolist() for b in head] for head in self.head_betas_
                ],
            }
        }
        if self._uses_bin_embedding:
            entries["weights"]["E"] = self.E_.tolist()
            entries["embedding_dim"] = self.embedding_dim
        entries["shared_trunk_spec"] = self._shared_trunk_spec_state()
        entries["head_n_hidden"] = list(self.head_n_hidden)
        entries["trunk_skip_connection"] = self.trunk_skip_connection
        return entries

    def _shared_trunk_spec_state(self) -> Dict[str, Any]:
        """Plain-container copy of the spec for ``.npz`` storage.

        Keras wraps list/dict attributes of a Model, and those wrappers would
        otherwise be pickled into the saved file.
        """
        spec = self.shared_trunk_spec
        state: Dict[str, Any] = {
            "probes": [str(p) for p in spec["probes"]],
            "parameters": [str(p) for p in spec["parameters"]],
            "probe_mode_index": [
                np.asarray(idx, dtype=np.int64) for idx in spec["probe_mode_index"]
            ],
            "gather_index": np.asarray(spec["gather_index"], dtype=np.int64),
            "n_modes": int(spec["n_modes"]),
            "trunk_parameters": [str(p) for p in spec["trunk_parameters"]],
            "trunk_param_index": np.asarray(
                spec["trunk_param_index"], dtype=np.int64
            ),
            "head_parameters": [
                [str(p) for p in head] for head in spec["head_parameters"]
            ],
            "head_param_index": [
                np.asarray(idx, dtype=np.int64) for idx in spec["head_param_index"]
            ],
        }
        if "per_probe_pairs" in spec:
            state["table_size"] = int(spec["table_size"])
            state["source_bins"] = [int(b) for b in spec["source_bins"]]
            state["lens_bins"] = [int(b) for b in spec["lens_bins"]]
            state["per_probe_pairs"] = [
                {
                    "name": str(p["name"]),
                    "slot_rows": np.asarray(p["slot_rows"], dtype=np.int64),
                    "n_pairs": int(p["n_pairs"]),
                    "n_ell_grid": int(p["n_ell_grid"]),
                    "output_offset": int(p["output_offset"]),
                    "pairs": [list(t) for t in p["pairs"]],
                }
                for p in spec["per_probe_pairs"]
            ]
        return state

    def _restore_architecture(self, data: Any) -> None:
        from .shared_trunk import spec_from_state as shared_trunk_spec_from_state

        weights = data["weights"].item()
        self.trunk_W_ = [np.array(w) for w in weights["trunk_W"]]
        self.trunk_b_ = [np.array(b) for b in weights["trunk_b"]]
        self.trunk_alphas_ = [np.array(a) for a in weights["trunk_alphas"]]
        self.trunk_betas_ = [np.array(b) for b in weights["trunk_betas"]]
        self.head_W_ = [[np.array(w) for w in head] for head in weights["head_W"]]
        self.head_b_ = [[np.array(b) for b in head] for head in weights["head_b"]]
        self.head_alphas_ = [
            [np.array(a) for a in head] for head in weights["head_alphas"]
        ]
        self.head_betas_ = [
            [np.array(b) for b in head] for head in weights["head_betas"]
        ]
        self.shared_trunk_spec = shared_trunk_spec_from_state(
            data["shared_trunk_spec"]
        )
        self.head_n_hidden = [int(n) for n in np.atleast_1d(data["head_n_hidden"])]
        self.trunk_skip_connection = bool(data["trunk_skip_connection"])
        if self.architecture_type == "SharedTrunkEmbMLP":
            self.E_ = np.array(weights["E"])
            self.embedding_dim = int(data["embedding_dim"])

    def _print_architecture_summary(self) -> None:
        """Print trunk / per-head parameter counts."""
        def block_params(widths: List[int], activate_last: bool) -> int:
            n_layers = len(widths) - 1
            total = sum(
                widths[i] * widths[i + 1] + widths[i + 1] for i in range(n_layers)
            )
            n_activated = n_layers if activate_last else n_layers - 1
            total += sum(2 * widths[i + 1] for i in range(n_activated))
            return total

        print(f"{'Block':<25} {'Shape':<28} {'Param #':<10}")
        print("-" * 65)

        total_embedding = 0
        if self._uses_bin_embedding:
            table_size = int(self.shared_trunk_spec["table_size"])
            total_embedding = table_size * self.embedding_dim
            print(
                f"{'BinEmbedding (shared)':<25} "
                f"{str([table_size, self.embedding_dim]):<28} "
                f"{total_embedding:>10}"
            )

        trunk_params = block_params(self.trunk_architecture, activate_last=True)
        print(
            f"{'Trunk (shared)':<25} {str(list(self.trunk_architecture)):<28} "
            f"{trunk_params:>10}"
        )
        total = trunk_params + total_embedding
        for i, (probe, widths) in enumerate(
            zip(self.probe_names, self.head_architectures)
        ):
            head_params = block_params(widths, activate_last=False)
            total += head_params
            label = "Head " + probe
            if self._uses_bin_embedding:
                pair = self.shared_trunk_spec["per_probe_pairs"][i]
                label += f" (x{int(pair['n_pairs'])} pairs)"
            print(f"{label:<25} {str(list(widths)):<28} {head_params:>10}")

        print("-" * 65)
        print(f"Trunk parameters: {list(self.shared_trunk_spec['trunk_parameters'])}")
        for probe, head in zip(
            self.probe_names, self.shared_trunk_spec["head_parameters"]
        ):
            print(f"Head parameters [{probe}]: {list(head) if head else '(none)'}")
        print(f"Skip connection into heads: {self.trunk_skip_connection}")
        print(f"Total params: {total:,}")
