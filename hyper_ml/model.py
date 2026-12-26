"""Pure-numpy hypergraph neural network (two or more layers, manual backpropagation).

Network structure (HGNN-style):

    H^(0) = X
    Z^(l) = Theta @ (H^(l-1) @ W^(l))          # hypergraph spectral propagation + linear transform
    H^(l) = ReLU(Z^(l))                          # hidden-layer activation (omitted on the last layer)
    logits = Z^(L)

Here ``Theta`` is a hypergraph propagation operator ([N, N], sparse) precomputed by
``hyper_ml.operators`` from the incidence matrix H and fixed during training; the trainable parameters are the layer weights
``W^(l)``. This structure corresponds to the HGNN paper's "spectral convolution layer + output layer", except that the propagation operator is
separated explicitly, enabling complete forward and backward propagation with numpy in a torch-free environment.

Optimizer: Adam (with weight decay), see ``Adam``.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    exp = np.exp(x)
    return exp / np.clip(exp.sum(axis=1, keepdims=True), 1e-12, None)


def _glorot(rng: np.random.Generator, fan_in: int, fan_out: int) -> np.ndarray:
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(np.float64)


class Adam:
    """Adam optimizer (sparse and dense parameters are treated uniformly as dense tensors)."""

    def __init__(self, params: List[np.ndarray], lr: float = 0.01, weight_decay: float = 5e-4,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.params = params
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads: List[np.ndarray]) -> None:
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            if self.weight_decay:
                g = g + self.weight_decay * p
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (g * g)
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class HypergraphNN:
    """NumPy hypergraph neural network."""

    def __init__(
        self,
        theta: sp.csr_matrix,
        num_features: int,
        num_classes: int,
        *,
        hidden: int = 16,
        layers: int = 2,
        dropout: float = 0.5,
        seed: int = 42,
    ) -> None:
        if layers < 1:
            raise ValueError("layers 至少为 1")
        self.theta = theta.tocsr()
        self.num_features = int(num_features)
        self.num_classes = int(num_classes)
        self.layers = int(layers)
        self.dropout = float(dropout)
        self.rng = np.random.default_rng(seed)

        dims = [self.num_features] + [int(hidden)] * (self.layers - 1) + [self.num_classes]
        self.dims = dims
        self.Ws: List[np.ndarray] = [
            _glorot(self.rng, dims[i], dims[i + 1]) for i in range(self.layers)
        ]

    # ── Forward / backward ──────────────────────────────────────────

    def forward(self, X: np.ndarray, *, training: bool = False) -> Tuple[np.ndarray, Dict]:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        acts = [X]
        cache: Dict[str, list] = {"M": [], "Z": [], "mask": []}
        h = X
        for l in range(self.layers):
            M = h @ self.Ws[l]
            Z = self.theta @ M
            cache["M"].append(M)
            cache["Z"].append(np.asarray(Z))
            if l < self.layers - 1:
                a = _relu(Z)
                if training and self.dropout > 0:
                    mask = (self.rng.random(a.shape) >= self.dropout) / (1.0 - self.dropout)
                    a = a * mask
                    cache["mask"].append(mask)
                else:
                    cache["mask"].append(None)
                h = a
                acts.append(h)
        cache["acts"] = acts
        return np.asarray(Z), cache

    def loss_and_grad(self, X: np.ndarray, y: np.ndarray, train_idx: np.ndarray) -> Tuple[float, List[np.ndarray]]:
        logits, cache = self.forward(X, training=True)
        n = int(train_idx.size)
        if n == 0:
            raise ValueError("训练集为空")
        logits_t = logits[train_idx]
        probs = _softmax(logits_t)
        onehot = np.zeros_like(probs)
        onehot[np.arange(n), y[train_idx]] = 1.0
        loss = float(-np.log(np.clip(probs[np.arange(n), y[train_idx]], 1e-12, None)).mean())

        dlogits = np.zeros_like(logits)
        dlogits[train_idx] = (probs - onehot) / n

        grads: List[Optional[np.ndarray]] = [None] * self.layers
        dout = dlogits
        acts = cache["acts"]
        for l in reversed(range(self.layers)):
            Z = cache["Z"][l]
            if l < self.layers - 1:
                mask = cache["mask"][l]
                dZ = dout * (Z > 0).astype(np.float64)
                if mask is not None:
                    dZ = dZ * mask
            else:
                dZ = dout
            dM = self.theta.T @ dZ
            grads[l] = acts[l].T @ dM
            dout = dM @ self.Ws[l].T
        return loss, [g for g in grads]  # type: ignore[return-value]

    # ── Inference ───────────────────────────────────────────────────

    def logits(self, X: np.ndarray) -> np.ndarray:
        out, _ = self.forward(X, training=False)
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.logits(X), axis=1)

    def embed(self, X: np.ndarray) -> np.ndarray:
        """Return the final hidden representation (falls back to the input features when there are no hidden layers)."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        h = X
        for l in range(max(0, self.layers - 1)):
            h = _relu(self.theta @ (h @ self.Ws[l]))
        return h

    # ── Parameter serialization ─────────────────────────────────────

    def get_params(self) -> List[np.ndarray]:
        return [np.asarray(w, dtype=np.float64) for w in self.Ws]

    def set_params(self, params: List[np.ndarray]) -> None:
        if len(params) != self.layers:
            raise ValueError(f"参数层数不匹配：期望 {self.layers}，得到 {len(params)}")
        self.Ws = [np.asarray(w, dtype=np.float64) for w in params]
