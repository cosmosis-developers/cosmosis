"""
``data_transformation = PCA_per_bin``: PCA run separately on each redshift-bin
pair of a 3x2pt data vector, with the coefficients concatenated into one
network target.

These functions read and set the transform state (``pca_blocks``, ``y_mean``,
``y_std`` and so on) on the :class:`..nn_emulator.NNEmulator` passed as ``emu``.
"""

import logging
from typing import Any, Dict, List

import numpy as np
import tensorflow as tf
from sklearn.decomposition import IncrementalPCA

from ..nn_emulator import DTYPE
from .vector_blocks import iter_bin_pairs

logger = logging.getLogger(__name__)


def pca_per_bin_transform(emu: Any, data: np.ndarray) -> np.ndarray:
    """PCA independently on each redshift-bin pair, then concatenate coeffs.

    For each contiguous ``(name, bin1, bin2)`` block: z-score modes →
    ``IncrementalPCA(n_components=min(n_pca, n_modes))`` → append coeffs.
    Optional amplitude prefactor is applied *before* this (in ``train``).
    """
    if emu.vector_metadata is None:
        raise ValueError(
            "PCA_per_bin requires vector metadata; call "
            "configure_bin_pair_pca() or configure_amplitude_prefactor() first."
        )
    data = np.asarray(data, dtype=float)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    n_samples, n_modes = data.shape
    blocks = iter_bin_pairs(
        emu.vector_metadata, spectra=emu.amplitude_prefactor_spectra
    )
    if not blocks:
        raise ValueError("PCA_per_bin: no bin-pair blocks found in metadata")

    pca_blocks: List[Dict[str, Any]] = []
    coeff_parts: List[np.ndarray] = []
    for block in blocks:
        idx = np.asarray(block["indices"], dtype=int)
        if idx.size == 0:
            continue
        y = data[:, idx]
        n_feat = y.shape[1]
        n_comp = min(int(emu.n_pca), n_feat, n_samples)
        if n_comp < 1:
            continue
        feat_mean = np.mean(y, axis=0)
        feat_std = np.maximum(np.std(y, axis=0), 1e-10)
        normalized = (y - feat_mean) / feat_std
        pca = IncrementalPCA(n_components=n_comp)
        pca.fit(normalized)
        coeffs = pca.transform(normalized)
        pca_blocks.append(
            {
                "name": block["name"],
                "bin1": int(block["bin1"]),
                "bin2": int(block["bin2"]),
                "indices": idx,
                "components": np.asarray(pca.components_, dtype=float),
                "features_mean": feat_mean,
                "features_std": feat_std,
                "n_comp": int(n_comp),
            }
        )
        coeff_parts.append(coeffs)

    if not coeff_parts:
        raise ValueError("PCA_per_bin: no usable bin-pair blocks after clamping n_pca")

    pca_data = np.concatenate(coeff_parts, axis=1)
    emu.pca_blocks = pca_blocks
    emu.pca_transform_matrix = None
    # Full-vector placeholders unused by per-bin backtransform
    emu.features_mean = np.zeros(n_modes)
    emu.features_std = np.ones(n_modes)

    emu.y_mean = np.mean(pca_data, axis=0)
    emu.y_std = np.maximum(np.std(pca_data, axis=0), 1e-10)
    logger.info(
        "PCA_per_bin: %d bin-pairs, n_pca_per_bin<=%d → %d concatenated coeffs "
        "(from %d modes)",
        len(pca_blocks),
        int(emu.n_pca),
        pca_data.shape[1],
        n_modes,
    )
    return (pca_data - emu.y_mean) / emu.y_std


def pca_per_bin_backtransform(emu: Any, model_datavector: np.ndarray) -> np.ndarray:
    """Inverse of :func:`pca_per_bin_transform` (PCA-coeff space → data)."""
    if not emu.pca_blocks:
        raise RuntimeError("PCA_per_bin backtransform: pca_blocks missing")
    coeffs = np.asarray(model_datavector, dtype=float)
    single = coeffs.ndim == 1
    if single:
        coeffs = coeffs.reshape(1, -1)
    n_modes = int(len(emu.modes)) if emu.modes is not None else 0
    if emu.vector_metadata and emu.vector_metadata.get("size"):
        n_modes = int(emu.vector_metadata["size"])
    if n_modes <= 0:
        n_modes = int(max(int(np.max(b["indices"])) for b in emu.pca_blocks) + 1)
    out = np.zeros((coeffs.shape[0], n_modes), dtype=float)
    offset = 0
    for block in emu.pca_blocks:
        n_comp = int(block["n_comp"])
        c = coeffs[:, offset:offset + n_comp]
        recon = np.dot(c, block["components"])
        out[:, block["indices"]] = (
            recon * block["features_std"] + block["features_mean"]
        )
        offset += n_comp
    if offset != coeffs.shape[1]:
        raise ValueError(
            f"PCA_per_bin backtransform: expected {offset} coeffs, got {coeffs.shape[1]}"
        )
    return out[0] if single else out


def pca_per_bin_backtransform_tf(
    emu: Any, pred_intermediate: "tf.Tensor", dtype=None
) -> "tf.Tensor":
    """TF inverse of per-bin-pair PCA.

    Bin-pair blocks are a contiguous partition of the flat theory vector in
    metadata order, so reconstructed segments are concatenated.
    """
    if dtype is None:
        dtype = DTYPE
    if not emu.pca_blocks:
        raise RuntimeError("PCA_per_bin TF backtransform: pca_blocks missing")

    single = len(pred_intermediate.shape) == 1
    coeffs = (
        tf.expand_dims(pred_intermediate, 0) if single else pred_intermediate
    )
    parts = []
    offset = 0
    for block in emu.pca_blocks:
        n_comp = int(block["n_comp"])
        c = coeffs[:, offset:offset + n_comp]
        components = tf.constant(block["components"], dtype=dtype)
        feat_std = tf.constant(block["features_std"], dtype=dtype)
        feat_mean = tf.constant(block["features_mean"], dtype=dtype)
        parts.append(tf.matmul(c, components) * feat_std + feat_mean)
        offset += n_comp
    out = tf.concat(parts, axis=-1)
    return out[0] if single else out
