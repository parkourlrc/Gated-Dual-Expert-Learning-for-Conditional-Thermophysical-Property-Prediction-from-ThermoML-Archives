from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def _set_torch_seed(seed: int) -> None:
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass(frozen=True)
class TorchMLPConfig:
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


class TorchFilmMLPRegressor:
    """
    A lightweight PyTorch regressor that:
      - consumes tabular structure features + condition features
      - optionally applies FiLM conditioning (gamma,beta from conditions)
      - supports early stopping using a provided validation set
    """

    def __init__(self, cfg: TorchMLPConfig):
        self.cfg = cfg
        self.state_dict_: dict[str, Any] | None = None
        self.x_cond_mean_: np.ndarray | None = None
        self.x_cond_std_: np.ndarray | None = None
        self.fitted_: bool = False

    def _build(self) -> Any:
        import torch
        import torch.nn as nn

        cfg = self.cfg
        d_struct = int(cfg.n_struct)
        d_cond = int(cfg.n_cond)
        d_in = d_struct + (d_cond if bool(cfg.concat_conditions) else 0)

        def mlp(d0: int, dims: tuple[int, ...]) -> nn.Sequential:
            layers: list[nn.Module] = []
            d = d0
            for h in dims:
                layers.append(nn.Linear(d, h))
                layers.append(nn.GELU())
                if cfg.dropout > 0:
                    layers.append(nn.Dropout(cfg.dropout))
                d = h
            return nn.Sequential(*layers)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.body = mlp(d_in, cfg.hidden_dims)
                last_dim = cfg.hidden_dims[-1] if len(cfg.hidden_dims) > 0 else d_in
                self.head = nn.Linear(last_dim, 1)
                self.film = bool(cfg.film and d_cond > 0)
                self.concat_conditions = bool(cfg.concat_conditions and d_cond > 0)
                if self.film:
                    self.cond_proj = nn.Sequential(
                        nn.Linear(d_cond, last_dim),
                        nn.GELU(),
                        nn.Linear(last_dim, 2 * last_dim),
                    )

            def forward(self, x_struct: torch.Tensor, x_cond: torch.Tensor | None) -> torch.Tensor:
                if self.concat_conditions and x_cond is not None:
                    x_in = torch.cat([x_struct, x_cond], dim=-1)
                else:
                    x_in = x_struct
                h = self.body(x_in)
                if self.film and x_cond is not None:
                    gb = self.cond_proj(x_cond)
                    gamma, beta = torch.chunk(gb, 2, dim=-1)
                    h = h * (1.0 + gamma) + beta
                return self.head(h).squeeze(-1)

        return Net()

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

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
        sample_weight_val: np.ndarray | None = None,
    ) -> "TorchFilmMLPRegressor":
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        cfg = self.cfg
        _set_torch_seed(int(cfg.seed))

        x_struct, x_cond = self._split_x(X)
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        if len(x_struct) != len(y):
            raise ValueError("X and y must have same length")

        if x_cond is not None:
            self._fit_cond_scaler(x_cond)
            x_cond = self._transform_cond(x_cond)

        if X_val is None or y_val is None:
            raise ValueError("TorchFilmMLPRegressor requires X_val and y_val for early stopping")
        x_struct_val, x_cond_val = self._split_x(X_val)
        y_val = np.asarray(y_val, dtype=np.float32).reshape(-1)
        if x_cond_val is not None:
            x_cond_val = self._transform_cond(x_cond_val)

        w = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float32).reshape(-1)
        wv = None if sample_weight_val is None else np.asarray(sample_weight_val, dtype=np.float32).reshape(-1)

        device = torch.device("cpu")
        model = self._build().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))

        def _make_loader(xs: np.ndarray, xc: np.ndarray | None, yy: np.ndarray, ww: np.ndarray | None, shuffle: bool) -> DataLoader:
            t_xs = torch.from_numpy(xs).to(device)
            if xc is None:
                t_xc = torch.empty((len(xs), 0), dtype=torch.float32, device=device)
            else:
                t_xc = torch.from_numpy(xc).to(device)
            t_y = torch.from_numpy(yy).to(device)
            if ww is None:
                t_w = torch.ones((len(xs),), dtype=torch.float32, device=device)
            else:
                t_w = torch.from_numpy(ww).to(device)
            ds = TensorDataset(t_xs, t_xc, t_y, t_w)
            return DataLoader(ds, batch_size=int(cfg.batch_size), shuffle=shuffle, drop_last=False)

        train_loader = _make_loader(x_struct, x_cond, y, w, shuffle=True)
        val_loader = _make_loader(x_struct_val, x_cond_val, y_val, wv, shuffle=False)

        best_rmse = float("inf")
        best_state: dict[str, Any] | None = None
        best_epoch = -1

        for epoch in range(int(cfg.max_epochs)):
            model.train()
            for xb_s, xb_c, yb, wb in train_loader:
                opt.zero_grad(set_to_none=True)
                xb_c_in = None if int(cfg.n_cond) == 0 else xb_c
                pred = model(xb_s, xb_c_in)
                loss = (wb * (pred - yb) ** 2).sum() / torch.clamp(wb.sum(), min=1e-12)
                loss.backward()
                opt.step()

            model.eval()
            se_sum = 0.0
            w_sum = 0.0
            with torch.no_grad():
                for xb_s, xb_c, yb, wb in val_loader:
                    xb_c_in = None if int(cfg.n_cond) == 0 else xb_c
                    pred = model(xb_s, xb_c_in)
                    se_sum += float((wb * (pred - yb) ** 2).sum().item())
                    w_sum += float(wb.sum().item())
            rmse = float(np.sqrt(se_sum / max(w_sum, 1e-12)))

            if rmse < best_rmse - 1e-10:
                best_rmse = rmse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = epoch
            elif epoch - best_epoch >= int(cfg.patience):
                break

        if best_state is None:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        self.state_dict_ = best_state
        self.fitted_ = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch

        if not self.fitted_ or self.state_dict_ is None:
            raise RuntimeError("Model not fitted")

        x_struct, x_cond = self._split_x(X)
        if x_cond is not None:
            x_cond = self._transform_cond(x_cond)

        device = torch.device("cpu")
        model = self._build().to(device)
        model.load_state_dict(self.state_dict_)
        model.eval()

        xs = torch.from_numpy(np.asarray(x_struct, dtype=np.float32)).to(device)
        if int(self.cfg.n_cond) == 0:
            xc_in = None
        else:
            xc = torch.from_numpy(np.asarray(x_cond, dtype=np.float32)).to(device)
            xc_in = xc
        with torch.no_grad():
            yhat = model(xs, xc_in).detach().cpu().numpy().astype(np.float64)
        return yhat.reshape(-1)

    def __getstate__(self) -> dict[str, Any]:
        return {
            "cfg": self.cfg,
            "state_dict_": self.state_dict_,
            "x_cond_mean_": self.x_cond_mean_,
            "x_cond_std_": self.x_cond_std_,
            "fitted_": self.fitted_,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.cfg = state["cfg"]
        self.state_dict_ = state.get("state_dict_", None)
        self.x_cond_mean_ = state.get("x_cond_mean_", None)
        self.x_cond_std_ = state.get("x_cond_std_", None)
        self.fitted_ = bool(state.get("fitted_", False))
