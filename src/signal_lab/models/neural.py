"""PyTorch neural & sequential forecasting baselines (MLP, GRU, PatchTST) with MPS/CPU fallback."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn


def _select_device() -> torch.device:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class _MLPNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class _GRUNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Reshape flat feature vector into 1-step sequence if 2D
        if x.ndim == 2:
            x = x.unsqueeze(1)
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class _PatchTSTNet(nn.Module):
    """Lightweight patched feature/temporal transformer encoder for tabular & sequence inputs."""

    def __init__(self, in_dim: int, d_model: int = 32, nhead: int = 4, patch_size: int = 4) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.pad = (patch_size - (in_dim % patch_size)) % patch_size
        self.n_patches = (in_dim + self.pad) // patch_size
        self.proj = nn.Linear(patch_size, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = torch.nn.functional.pad(x, (0, self.pad))
        patches = x.view(x.shape[0], self.n_patches, self.patch_size)
        tokens = self.proj(patches) + self.pos_emb
        encoded = self.encoder(tokens).mean(dim=1)
        return self.head(encoded).squeeze(-1)


class _BaseTorchRegressor:
    """Shared training/prediction wrapper for PyTorch baselines."""

    def __init__(self, epochs: int = 15, lr: float = 1e-3, batch_size: int = 512, seed: int = 42) -> None:
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.seed = seed
        self.device = _select_device()
        self.scaler = StandardScaler()
        self.net: nn.Module | None = None

    def _build_net(self, in_dim: int) -> nn.Module:
        raise NotImplementedError

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> _BaseTorchRegressor:
        torch.manual_seed(self.seed)
        X_s = self.scaler.fit_transform(np.asarray(X, dtype=np.float32))
        y_arr = np.asarray(y, dtype=np.float32)
        w_arr = (
            np.ones(len(y_arr), dtype=np.float32)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float32)
        )

        self.net = self._build_net(X_s.shape[1]).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(self.epochs, 1))
        huber = nn.SmoothL1Loss(reduction="none", beta=1.0)

        ds = torch.utils.data.TensorDataset(
            torch.from_numpy(X_s), torch.from_numpy(y_arr), torch.from_numpy(w_arr)
        )
        loader = torch.utils.data.DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        self.net.train()
        for _ in range(self.epochs):
            for xb, yb, wb in loader:
                xb, yb, wb = xb.to(self.device), yb.to(self.device), wb.to(self.device)
                opt.zero_grad()
                pred = self.net(xb)
                loss = torch.mean(wb * huber(pred, yb))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
                opt.step()
            scheduler.step()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        X_s = self.scaler.transform(np.asarray(X, dtype=np.float32))
        self.net.eval()
        with torch.no_grad():
            xb = torch.from_numpy(X_s).to(self.device)
            return self.net(xb).cpu().numpy().astype(float)


class MLPBaseline(_BaseTorchRegressor):
    """Regularized tabular MLP forecasting baseline."""

    def __init__(self, hidden_dim: int = 64, epochs: int = 15, lr: float = 1e-3, seed: int = 42) -> None:
        super().__init__(epochs=epochs, lr=lr, seed=seed)
        self.hidden_dim = hidden_dim

    def _build_net(self, in_dim: int) -> nn.Module:
        return _MLPNet(in_dim, hidden_dim=self.hidden_dim)


class GRUBaseline(_BaseTorchRegressor):
    """GRU recurrent forecasting baseline."""

    def __init__(self, hidden_dim: int = 32, epochs: int = 15, lr: float = 1e-3, seed: int = 42) -> None:
        super().__init__(epochs=epochs, lr=lr, seed=seed)
        self.hidden_dim = hidden_dim

    def _build_net(self, in_dim: int) -> nn.Module:
        return _GRUNet(in_dim, hidden_dim=self.hidden_dim)


class PatchTSTBaseline(_BaseTorchRegressor):
    """Patched Transformer (PatchTST-style) forecasting baseline."""

    def __init__(
        self, d_model: int = 32, nhead: int = 4, patch_size: int = 4, epochs: int = 15, lr: float = 1e-3, seed: int = 42
    ) -> None:
        super().__init__(epochs=epochs, lr=lr, seed=seed)
        self.d_model = d_model
        self.nhead = nhead
        self.patch_size = patch_size

    def _build_net(self, in_dim: int) -> nn.Module:
        return _PatchTSTNet(in_dim, d_model=self.d_model, nhead=self.nhead, patch_size=self.patch_size)
