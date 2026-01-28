from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class NumpyFilmMLPConfig:
    n_struct: int
    n_cond: int
    hidden_dims: tuple[int, ...] = (512, 256)
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    max_epochs: int = 500
    patience: int = 50
    seed: int = 0
    film: bool = True
    concat_conditions: bool = True


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(x.dtype, copy=False)


class _Adam:
    def __init__(self, params: list[np.ndarray], lr: float, weight_decay: float, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.params = params
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.t = 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads: list[np.ndarray]) -> None:
        self.t += 1
        lr_t = self.lr * (np.sqrt(1.0 - self.beta2**self.t) / (1.0 - self.beta1**self.t))
        for i, (p, g) in enumerate(zip(self.params, grads)):
            if self.weight_decay > 0:
                g = g + self.weight_decay * p
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g * g)
            p -= lr_t * self.m[i] / (np.sqrt(self.v[i]) + self.eps)


class NumpyFilmMLPRegressor:
    """
    NumPy implementation of a conditional MLP (FiLM + optional condition concatenation)
    with early stopping on a provided validation set.
    """

    def __init__(self, cfg: NumpyFilmMLPConfig):
        self.cfg = cfg
        self.x_struct_mean_: np.ndarray | None = None
        self.x_struct_std_: np.ndarray | None = None
        self.x_cond_mean_: np.ndarray | None = None
        self.x_cond_std_: np.ndarray | None = None
        self.params_: list[np.ndarray] | None = None
        self.best_params_: list[np.ndarray] | None = None
        self.fitted_: bool = False

    def _split_x(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        X = np.asarray(X, dtype=np.float32)
        n_struct = int(self.cfg.n_struct)
        n_cond = int(self.cfg.n_cond)
        if X.ndim != 2:
            raise ValueError("X must be 2D array")
        if n_struct <= 0 or n_struct > X.shape[1]:
            raise ValueError("Invalid n_struct for input X")
        x_struct = X[:, :n_struct]
        if n_cond <= 0:
            return x_struct, None
        if n_struct + n_cond > X.shape[1]:
            raise ValueError("n_struct + n_cond exceeds X dimension")
        x_cond = X[:, n_struct : n_struct + n_cond]
        return x_struct, x_cond

    def _fit_cond_scaler(self, x_cond: np.ndarray) -> None:
        mu = np.nanmean(x_cond, axis=0).astype(np.float32)
        sd = np.nanstd(x_cond, axis=0).astype(np.float32)
        sd = np.where(sd > 0, sd, 1.0).astype(np.float32)
        self.x_cond_mean_ = mu
        self.x_cond_std_ = sd

    def _transform_cond(self, x_cond: np.ndarray) -> np.ndarray:
        if self.x_cond_mean_ is None or self.x_cond_std_ is None:
            raise RuntimeError("Condition scaler not fitted")
        return ((x_cond - self.x_cond_mean_) / self.x_cond_std_).astype(np.float32)

    def _fit_struct_scaler(self, x_struct: np.ndarray) -> None:
        mu = np.nanmean(x_struct, axis=0).astype(np.float32)
        sd = np.nanstd(x_struct, axis=0).astype(np.float32)
        sd = np.where(sd > 0, sd, 1.0).astype(np.float32)
        self.x_struct_mean_ = mu
        self.x_struct_std_ = sd

    def _transform_struct(self, x_struct: np.ndarray) -> np.ndarray:
        if self.x_struct_mean_ is None or self.x_struct_std_ is None:
            raise RuntimeError("Structure scaler not fitted")
        return ((x_struct - self.x_struct_mean_) / self.x_struct_std_).astype(np.float32)

    def _init_params(self, d_in: int, d_cond: int, hidden_dims: tuple[int, ...], seed: int) -> list[np.ndarray]:
        rng = np.random.default_rng(int(seed))

        def init_w(shape: tuple[int, ...]) -> np.ndarray:
            # He init for ReLU
            fan_in = float(shape[0])
            scale = np.sqrt(2.0 / max(fan_in, 1.0))
            return (rng.standard_normal(shape).astype(np.float32) * scale).astype(np.float32)

        params: list[np.ndarray] = []
        d = d_in
        for h in hidden_dims:
            params.append(init_w((d, h)))
            params.append(np.zeros((h,), dtype=np.float32))
            d = h

        # head
        params.append(init_w((d, 1)))
        params.append(np.zeros((1,), dtype=np.float32))

        # FiLM conditioning network (two-layer MLP): d_cond -> d -> 2d
        if bool(self.cfg.film) and d_cond > 0:
            params.append(init_w((d_cond, d)))
            params.append(np.zeros((d,), dtype=np.float32))
            params.append(init_w((d, 2 * d)))
            params.append(np.zeros((2 * d,), dtype=np.float32))

        return params

    def _forward(
        self,
        x_struct: np.ndarray,
        x_cond: np.ndarray | None,
        *,
        train: bool,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        cfg = self.cfg
        if self.params_ is None:
            raise RuntimeError("Parameters not initialized")

        n_cond = int(cfg.n_cond)
        film = bool(cfg.film and n_cond > 0 and x_cond is not None)
        concat = bool(cfg.concat_conditions and n_cond > 0 and x_cond is not None)

        x_in = x_struct
        if concat and x_cond is not None:
            x_in = np.concatenate([x_struct, x_cond], axis=1)

        hidden_dims = cfg.hidden_dims
        n_layers = len(hidden_dims)
        cache: dict[str, Any] = {"x_in": x_in, "film": film, "concat": concat}

        idx = 0
        h = x_in
        for li in range(n_layers):
            W = self.params_[idx]
            b = self.params_[idx + 1]
            idx += 2
            z = h @ W + b
            a = _relu(z)
            if train and cfg.dropout > 0:
                mask = (rng.random(a.shape, dtype=np.float32) >= cfg.dropout).astype(np.float32)
                a = a * mask / (1.0 - cfg.dropout)
                cache[f"drop_mask_{li}"] = mask
            cache[f"h_{li}"] = h
            cache[f"z_{li}"] = z
            h = a

        # FiLM on last hidden representation
        if film and x_cond is not None:
            # parameters at tail: Wc1, bc1, Wc2, bc2
            Wc1, bc1, Wc2, bc2 = self.params_[-4], self.params_[-3], self.params_[-2], self.params_[-1]
            zc1 = x_cond @ Wc1 + bc1
            hc1 = _relu(zc1)
            gb = hc1 @ Wc2 + bc2
            d = h.shape[1]
            gamma = gb[:, :d]
            beta = gb[:, d:]
            h = h * (1.0 + gamma) + beta
            cache["zc1"] = zc1
            cache["hc1"] = hc1
            cache["gamma"] = gamma
            cache["beta"] = beta

        # head
        W_out = self.params_[idx]
        b_out = self.params_[idx + 1]
        yhat = (h @ W_out + b_out).reshape(-1)
        cache["h_last"] = h
        cache["W_out_idx"] = idx
        return yhat, cache

    def _backward(
        self,
        cache: dict[str, Any],
        *,
        x_cond: np.ndarray | None,
        grad_yhat: np.ndarray,
    ) -> list[np.ndarray]:
        cfg = self.cfg
        if self.params_ is None:
            raise RuntimeError("Parameters not initialized")

        hidden_dims = cfg.hidden_dims
        n_layers = len(hidden_dims)
        grads = [np.zeros_like(p) for p in self.params_]

        idx_out = int(cache["W_out_idx"])
        h_last = cache["h_last"]
        dW_out = h_last.T @ grad_yhat[:, None]
        db_out = np.sum(grad_yhat)
        grads[idx_out] = dW_out.astype(np.float32)
        grads[idx_out + 1] = np.array([db_out], dtype=np.float32)

        grad_h = (grad_yhat[:, None] @ self.params_[idx_out].T).astype(np.float32)

        # FiLM gradients if enabled
        film = bool(cache.get("film", False))
        if film and x_cond is not None:
            gamma = cache["gamma"]
            beta = cache["beta"]
            # h_after = h_before*(1+gamma) + beta
            # grad wrt beta is grad_h, wrt gamma is grad_h * h_before
            # need h_before: output of last activation before FiLM
            h_before = cache[f"z_{n_layers-1}"]
            # h_before after relu and dropout
            h_before = _relu(h_before)
            if cfg.dropout > 0 and f"drop_mask_{n_layers-1}" in cache:
                mask = cache[f"drop_mask_{n_layers-1}"]
                h_before = h_before * mask / (1.0 - cfg.dropout)
            grad_beta = grad_h
            grad_gamma = grad_h * h_before
            grad_h = grad_h * (1.0 + gamma)

            d = grad_h.shape[1]
            grad_gb = np.concatenate([grad_gamma, grad_beta], axis=1).astype(np.float32)
            hc1 = cache["hc1"]
            zc1 = cache["zc1"]

            Wc2, bc2 = self.params_[-2], self.params_[-1]
            grads[-2] = (hc1.T @ grad_gb).astype(np.float32)
            grads[-1] = np.sum(grad_gb, axis=0).astype(np.float32)

            grad_hc1 = (grad_gb @ Wc2.T).astype(np.float32)
            grad_zc1 = grad_hc1 * _relu_grad(zc1)
            Wc1, bc1 = self.params_[-4], self.params_[-3]
            grads[-4] = (x_cond.T @ grad_zc1).astype(np.float32)
            grads[-3] = np.sum(grad_zc1, axis=0).astype(np.float32)

        # Backprop through hidden layers
        # params layout: [W0,b0, W1,b1, ..., Wout,bout, (optional film params...)]
        for li in reversed(range(n_layers)):
            z = cache[f"z_{li}"]
            h_prev = cache[f"h_{li}"]
            grad_z = grad_h * _relu_grad(z)
            if cfg.dropout > 0 and f"drop_mask_{li}" in cache:
                mask = cache[f"drop_mask_{li}"]
                grad_z = grad_z * mask / (1.0 - cfg.dropout)

            W_idx = 2 * li
            grads[W_idx] = (h_prev.T @ grad_z).astype(np.float32)
            grads[W_idx + 1] = np.sum(grad_z, axis=0).astype(np.float32)
            grad_h = (grad_z @ self.params_[W_idx].T).astype(np.float32)

        return grads

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
        sample_weight_val: np.ndarray | None = None,
    ) -> "NumpyFilmMLPRegressor":
        cfg = self.cfg
        rng = np.random.default_rng(int(cfg.seed))

        x_struct, x_cond = self._split_x(X)
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        if len(x_struct) != len(y):
            raise ValueError("X and y must have same length")

        if X_val is None or y_val is None:
            raise ValueError("NumpyFilmMLPRegressor requires X_val and y_val for early stopping")

        x_struct_val, x_cond_val = self._split_x(X_val)
        y_val = np.asarray(y_val, dtype=np.float32).reshape(-1)

        self._fit_struct_scaler(x_struct)
        x_struct = self._transform_struct(x_struct)
        x_struct_val = self._transform_struct(x_struct_val)

        if x_cond is not None:
            self._fit_cond_scaler(x_cond)
            x_cond = self._transform_cond(x_cond)
        if x_cond_val is not None:
            if self.x_cond_mean_ is None:
                raise RuntimeError("Condition scaler not fitted")
            x_cond_val = self._transform_cond(x_cond_val)

        w = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float32).reshape(-1)
        wv = None if sample_weight_val is None else np.asarray(sample_weight_val, dtype=np.float32).reshape(-1)
        if w is None:
            w = np.ones((len(y),), dtype=np.float32)
        if wv is None:
            wv = np.ones((len(y_val),), dtype=np.float32)

        d_cond = int(cfg.n_cond) if x_cond is not None else 0
        concat = bool(cfg.concat_conditions and d_cond > 0)
        d_in = int(cfg.n_struct) + (d_cond if concat else 0)
        self.params_ = self._init_params(d_in=d_in, d_cond=d_cond, hidden_dims=cfg.hidden_dims, seed=int(cfg.seed))
        opt = _Adam(self.params_, lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))

        best_rmse = float("inf")
        best_epoch = -1
        self.best_params_ = [p.copy() for p in self.params_]

        n = len(y)
        batch_size = max(8, int(cfg.batch_size))
        indices = np.arange(n, dtype=int)

        def eval_rmse(xs: np.ndarray, xc: np.ndarray | None, yy: np.ndarray, ww: np.ndarray) -> float:
            yhat, _ = self._forward(xs, xc, train=False, rng=rng)
            se = ww * (yhat.astype(np.float32) - yy) ** 2
            return float(np.sqrt(float(se.sum()) / max(float(ww.sum()), 1e-12)))

        for epoch in range(int(cfg.max_epochs)):
            rng.shuffle(indices)
            for start in range(0, n, batch_size):
                idx = indices[start : start + batch_size]
                xb_s = x_struct[idx]
                yb = y[idx]
                wb = w[idx]
                xb_c = None if x_cond is None else x_cond[idx]

                yhat, cache = self._forward(xb_s, xb_c, train=True, rng=rng)
                diff = (yhat.astype(np.float32) - yb).astype(np.float32)
                denom = float(np.sum(wb)) if float(np.sum(wb)) > 0 else 1.0
                grad_yhat = (2.0 * wb / denom) * diff
                grads = self._backward(cache, x_cond=xb_c, grad_yhat=grad_yhat.astype(np.float32))
                opt.step(grads)

            rmse = eval_rmse(x_struct_val, x_cond_val, y_val, wv)
            if rmse < best_rmse - 1e-10:
                best_rmse = rmse
                best_epoch = epoch
                self.best_params_ = [p.copy() for p in self.params_]
            elif epoch - best_epoch >= int(cfg.patience):
                break

        if self.best_params_ is None:
            self.best_params_ = [p.copy() for p in self.params_]
        self.params_ = [p.copy() for p in self.best_params_]
        self.fitted_ = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted_ or self.params_ is None:
            raise RuntimeError("Model not fitted")
        x_struct, x_cond = self._split_x(X)
        x_struct = self._transform_struct(x_struct)
        if x_cond is not None:
            x_cond = self._transform_cond(x_cond)
        rng = np.random.default_rng(0)
        yhat, _ = self._forward(x_struct, x_cond, train=False, rng=rng)
        return yhat.astype(np.float64).reshape(-1)

    def __getstate__(self) -> dict[str, Any]:
        return {
            "cfg": self.cfg,
            "x_struct_mean_": self.x_struct_mean_,
            "x_struct_std_": self.x_struct_std_,
            "x_cond_mean_": self.x_cond_mean_,
            "x_cond_std_": self.x_cond_std_,
            "params_": self.params_,
            "fitted_": self.fitted_,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.cfg = state["cfg"]
        self.x_struct_mean_ = state.get("x_struct_mean_", None)
        self.x_struct_std_ = state.get("x_struct_std_", None)
        self.x_cond_mean_ = state.get("x_cond_mean_", None)
        self.x_cond_std_ = state.get("x_cond_std_", None)
        self.params_ = state.get("params_", None)
        self.best_params_ = None
        self.fitted_ = bool(state.get("fitted_", False))
