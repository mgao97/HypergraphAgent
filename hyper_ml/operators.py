"""Hypergraph convolution operators (numpy / scipy implementation, no heavy dependencies).

Incidence matrix H [N, M], hyperedge weights w [M]:

- HGNN  : Theta = Dv^{-1/2} H W De^{-1} H^T Dv^{-1/2}   symmetrically normalized spectral convolution
- HyperGCN: Theta = Dv^{-1} H W De^{-1} H^T              random-walk-style normalization
- HNHN  : two-stage node<->hyperedge propagation with a nonlinearity inserted in between
- UniGNN: GCN-style propagation after clique expansion (A = H W H^T; self-loops removed, then added back)

Unified entry point ``hypergraph_conv``: given a node feature matrix X [N, F], return the node
embeddings [N, F] after K propagation layers.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sp

from hyper_engine import hypergraph_structure as _hs

MODELS = ("hgnn", "hgcn", "hnhn", "unignn")


def _sym_normalize(H: sp.csr_matrix, weights: Optional[np.ndarray]):
    """Return the symmetrically normalized matrices (Dv^{-1/2}, De^{-1}, W)."""
    n, m = H.shape
    W = sp.diags(weights) if weights is not None else sp.identity(m, format="csr")
    dv = np.asarray(H @ (weights if weights is not None else np.ones(m))).ravel()
    de = np.asarray(H.sum(axis=0)).ravel()
    inv_dv_sqrt = np.where(dv > 0, 1.0 / np.sqrt(np.maximum(dv, 1e-12)), 0.0)
    inv_de = np.where(de > 0, 1.0 / np.maximum(de, 1e-12), 0.0)
    Dv = sp.diags(inv_dv_sqrt)
    De = sp.diags(inv_de)
    return Dv, De, W


def hypergraph_operator(H: sp.csr_matrix, weights: Optional[np.ndarray], model: str):
    """Construct the symmetric/random-walk normalized operator Theta [N, N]."""
    model = model.lower()
    if model == "hnhn":
        raise ValueError("hnhn 为两段式传播，请使用 hypergraph_conv(model='hnhn')")
    Dv, De, W = _sym_normalize(H, weights)
    if model == "hgnn":
        Theta = Dv @ H @ W @ De @ H.T @ Dv
    elif model == "hgcn":
        n, m = H.shape
        dv = np.asarray(H @ (weights if weights is not None else np.ones(m))).ravel()
        inv_dv = np.where(dv > 0, 1.0 / np.maximum(dv, 1e-12), 0.0)
        Theta = sp.diags(inv_dv) @ H @ W @ De @ H.T
    elif model == "unignn":
        # Clique expansion + GCN normalization: A = H W H^T (remove self-loops, then add self-loops)
        A = (H @ W @ H.T).tocoo()
        off = A.row != A.col
        A = sp.csr_matrix((A.data[off], (A.row[off], A.col[off])), shape=A.shape)
        A = A + sp.identity(A.shape[0], format="csr")
        deg = np.asarray(A.sum(axis=1)).ravel()
        inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
        D = sp.diags(inv_sqrt)
        Theta = D @ A @ D
    else:
        raise ValueError(f"未知模型: {model}（可选: {', '.join(MODELS)}）")
    return Theta.tocsr()


def _propagate_step(X: np.ndarray, Theta) -> np.ndarray:
    return np.asarray(Theta @ X)


def _hnhn_step(X: np.ndarray, H: sp.csr_matrix, weights, nonlinearity) -> np.ndarray:
    """Two-stage HNHN: node -> hyperedge -> node, with one nonlinearity in between and one at the end."""
    n, m = H.shape
    w = weights if weights is not None else np.ones(m)
    dv = np.asarray(H @ w).ravel()
    de = np.asarray(H.sum(axis=0)).ravel()
    inv_dv_sqrt = np.where(dv > 0, 1.0 / np.sqrt(np.maximum(dv, 1e-12)), 0.0)
    inv_de_sqrt = np.where(de > 0, 1.0 / np.sqrt(np.maximum(de, 1e-12)), 0.0)
    W = sp.diags(w)
    # E = De^{-1/2} W H^T Dv^{-1/2} X
    E = sp.diags(inv_de_sqrt) @ W @ H.T @ sp.diags(inv_dv_sqrt) @ X
    E = nonlinearity(E)
    # X' = Dv^{-1/2} H De^{-1/2} E
    Xn = sp.diags(inv_dv_sqrt) @ H @ sp.diags(inv_de_sqrt) @ E
    return nonlinearity(Xn)


def hypergraph_conv(
    X: np.ndarray,
    H: sp.csr_matrix,
    weights: Optional[np.ndarray] = None,
    *,
    model: str = "hgnn",
    layers: int = 2,
) -> np.ndarray:
    """K-layer hypergraph convolution; return node embeddings."""
    model = (model or "hgnn").lower()
    if model not in MODELS:
        raise ValueError(f"未知模型: {model}（可选: {', '.join(MODELS)}）")
    X = np.asarray(X, dtype=np.float64)
    relu = lambda A: np.maximum(A, 0.0)  # noqa: E731
    out = X
    for i in range(max(1, int(layers))):
        if model == "hnhn":
            out = _hnhn_step(out, H, weights, relu)
        else:
            Theta = hypergraph_operator(H, weights, model)
            out = _propagate_step(out, Theta)
            if i < layers - 1:
                out = relu(out)
    return out
