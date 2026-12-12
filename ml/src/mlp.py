"""PyTorch multilayer perceptron with a scikit-learn-like interface."""

from __future__ import annotations

import copy
import io
import logging
import time
from typing import Any, Callable

import numpy as np
import torch
from scipy import sparse
from torch import nn

logger = logging.getLogger(__name__)


def build_network(
    n_features: int,
    n_classes: int,
    hidden_dims: list[int],
    dropout: float,
    batch_norm: bool,
) -> nn.Sequential:
    """Stack of Linear -> (BatchNorm) -> ReLU -> Dropout blocks and a linear output."""
    layers: list[nn.Module] = []
    previous = n_features
    for width in hidden_dims:
        layers.append(nn.Linear(previous, width))
        if batch_norm:
            layers.append(nn.BatchNorm1d(width))
        layers.extend([nn.ReLU(), nn.Dropout(dropout)])
        previous = width
    layers.append(nn.Linear(previous, n_classes))
    return nn.Sequential(*layers)


def to_dense_tensor(X: sparse.spmatrix | np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert a 0/1 matrix to a float32 tensor on ``device``."""
    dense = X.toarray() if sparse.issparse(X) else np.asarray(X)
    return torch.from_numpy(dense.astype(np.float32, copy=False)).to(device)


class TorchMLPClassifier:
    """Trains with AdamW, ReduceLROnPlateau and early stopping on validation loss."""

    def __init__(
        self,
        n_classes: int,
        hidden_dims: list[int],
        dropout: float = 0.3,
        batch_norm: bool = True,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 1024,
        max_epochs: int = 60,
        early_stopping_patience: int = 6,
        lr_scheduler_patience: int = 2,
        lr_scheduler_factor: float = 0.5,
        seed: int = 42,
        device: str | None = None,
    ) -> None:
        self.n_classes = n_classes
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.batch_norm = batch_norm
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.early_stopping_patience = early_stopping_patience
        self.lr_scheduler_patience = lr_scheduler_patience
        self.lr_scheduler_factor = lr_scheduler_factor
        self.seed = seed
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.network: nn.Sequential | None = None
        self.history: list[dict[str, float]] = []
        self.best_epoch: int | None = None

    # ------------------------------------------------------------------
    def fit(
        self,
        X_train: sparse.spmatrix,
        y_train: np.ndarray,
        X_val: sparse.spmatrix,
        y_val: np.ndarray,
        on_epoch_end: Callable[[int, float], None] | None = None,
    ) -> "TorchMLPClassifier":
        """Train; the validation split drives the scheduler and early stopping.

        ``on_epoch_end(epoch, val_top1)`` is called after every epoch; tuning
        uses it to report progress to Optuna, which may raise to prune the trial.
        """
        torch.manual_seed(self.seed)
        generator = torch.Generator(device="cpu").manual_seed(self.seed)

        X_tr = to_dense_tensor(X_train, self.device)
        y_tr = torch.from_numpy(y_train.astype(np.int64)).to(self.device)
        X_va = to_dense_tensor(X_val, self.device)
        y_va = torch.from_numpy(y_val.astype(np.int64)).to(self.device)

        self.network = build_network(
            X_tr.shape[1], self.n_classes, self.hidden_dims, self.dropout, self.batch_norm
        ).to(self.device)
        optimizer = torch.optim.AdamW(
            self.network.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=self.lr_scheduler_factor,
            patience=self.lr_scheduler_patience,
        )
        loss_fn = nn.CrossEntropyLoss()

        best_loss, best_state, stale = float("inf"), None, 0
        n = X_tr.shape[0]
        for epoch in range(1, self.max_epochs + 1):
            start = time.perf_counter()
            self.network.train()
            order = torch.randperm(n, generator=generator).to(self.device)
            running = 0.0
            for i in range(0, n, self.batch_size):
                idx = order[i:i + self.batch_size]
                if idx.numel() < 2 and self.batch_norm:
                    continue  # BatchNorm cannot train on a single row
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(self.network(X_tr[idx]), y_tr[idx])
                loss.backward()
                optimizer.step()
                running += loss.item() * idx.numel()

            val_loss, val_acc = self._evaluate(X_va, y_va, loss_fn)
            scheduler.step(val_loss)
            self.history.append({
                "epoch": epoch,
                "train_loss": running / n,
                "val_loss": val_loss,
                "val_top1": val_acc,
                "lr": optimizer.param_groups[0]["lr"],
                "seconds": time.perf_counter() - start,
            })
            logger.info(
                "epoch %02d | train %.4f | val %.4f | val top1 %.4f | lr %.1e",
                epoch, running / n, val_loss, val_acc, optimizer.param_groups[0]["lr"],
            )
            if on_epoch_end is not None:
                on_epoch_end(epoch, val_acc)
            if val_loss < best_loss - 1e-4:
                best_loss, stale, self.best_epoch = val_loss, 0, epoch
                best_state = copy.deepcopy(self.network.state_dict())
            else:
                stale += 1
                if stale >= self.early_stopping_patience:
                    logger.info("Early stopping at epoch %d (best %d)", epoch, self.best_epoch)
                    break

        if best_state is not None:
            self.network.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def _evaluate(
        self, X: torch.Tensor, y: torch.Tensor, loss_fn: nn.Module
    ) -> tuple[float, float]:
        self.network.eval()
        total_loss, correct = 0.0, 0
        for i in range(0, X.shape[0], 8192):
            logits = self.network(X[i:i + 8192])
            total_loss += loss_fn(logits, y[i:i + 8192]).item() * logits.shape[0]
            correct += (logits.argmax(1) == y[i:i + 8192]).sum().item()
        return total_loss / X.shape[0], correct / X.shape[0]

    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict_proba(self, X: sparse.spmatrix | np.ndarray) -> np.ndarray:
        """Softmax probabilities, shape (n_rows, n_classes)."""
        if self.network is None:
            raise RuntimeError("Model is not fitted")
        self.network.eval()
        X_t = to_dense_tensor(X, self.device)
        out = [
            torch.softmax(self.network(X_t[i:i + 8192]), dim=1).cpu()
            for i in range(0, X_t.shape[0], 8192)
        ]
        return torch.cat(out).numpy()

    def to_device(self, device: str) -> "TorchMLPClassifier":
        """Move the trained network (e.g. to CPU for serving)."""
        self.device = torch.device(device)
        if self.network is not None:
            self.network.to(self.device)
        return self

    def serialized_size_bytes(self) -> int:
        """Size of the saved state_dict."""
        buffer = io.BytesIO()
        torch.save(self.network.state_dict(), buffer)
        return buffer.getbuffer().nbytes

    def get_config(self) -> dict[str, Any]:
        """Hyperparameters needed to rebuild the network."""
        return {
            "hidden_dims": self.hidden_dims, "dropout": self.dropout,
            "batch_norm": self.batch_norm, "lr": self.lr,
            "weight_decay": self.weight_decay, "batch_size": self.batch_size,
            "best_epoch": self.best_epoch, "device": str(self.device),
        }
