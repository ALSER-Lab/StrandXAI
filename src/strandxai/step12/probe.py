"""The standardised linear logistic readout, and the Step 6B bridge head.

The primary readout is deliberately the simplest thing that can be stated
exactly: z-score the pooled features using statistics computed on the
**training split only**, then fit a plain logistic regression. Because that fit
is convex and deterministic, two fits on the same feature matrix are bitwise
identical — which is precisely why the forward-only regime cannot supply three
independent seeds, and why this module reports ``n_effective_fits``.

``OriginalHead`` reimplements the checkpoint's own ``EsmClassificationHead``
(dropout -> dense -> tanh -> dropout -> out_proj) on cached CLS features, with
Step 6B's frozen-system training settings. It exists to separate *pooling*
effects from *classifier-head* effects. It is not a claim of exact
reproduction of Step 6B.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["Standardiser", "LinearProbe", "fit_probe", "OriginalHead", "C_GRID"]

#: Declared before any test prediction was scored.
C_GRID = (0.01, 0.1, 1.0, 10.0)


@dataclass
class Standardiser:
    """Per-feature z-score fitted on training features only."""

    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, features: np.ndarray) -> "Standardiser":
        mean = features.mean(axis=0)
        scale = features.std(axis=0)
        # A constant feature carries no information; mapping it to 0 is
        # correct and avoids a divide-by-zero that would produce NaNs.
        scale = np.where(scale < 1e-8, 1.0, scale)
        return cls(mean=mean, scale=scale)

    def transform(self, features: np.ndarray) -> np.ndarray:
        return (features - self.mean) / self.scale


@dataclass
class LinearProbe:
    """A fitted standardiser + logistic regression, with its provenance."""

    standardiser: Standardiser
    coef: np.ndarray
    intercept: float
    C: float
    val_auroc: float
    n_train: int
    n_effective_fits: int = 1
    notes: dict = field(default_factory=dict)

    def logit(self, features: np.ndarray) -> np.ndarray:
        return self.standardiser.transform(features) @ self.coef + self.intercept

    def proba(self, features: np.ndarray) -> np.ndarray:
        z = self.logit(features)
        # Numerically stable logistic.
        out = np.empty_like(z, dtype=np.float64)
        pos, neg = z >= 0, z < 0
        out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        exp_z = np.exp(z[neg])
        out[neg] = exp_z / (1.0 + exp_z)
        return out

    def fingerprint(self) -> str:
        """Stable hash of the fitted parameters, to detect duplicate fits."""
        import hashlib

        h = hashlib.sha256()
        for array in (self.standardiser.mean, self.standardiser.scale, self.coef):
            h.update(np.ascontiguousarray(array, dtype=np.float64).tobytes())
        h.update(np.float64(self.intercept).tobytes())
        return h.hexdigest()[:16]


def _auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based AUROC with correct handling of ties."""
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fit_probe(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    *,
    c_grid: tuple[float, ...] = C_GRID,
) -> LinearProbe:
    """Fit the declared readout. ``C`` is chosen on VALIDATION AUROC only.

    The test split is never consulted here, directly or indirectly.
    """
    from sklearn.linear_model import LogisticRegression

    standardiser = Standardiser.fit(train_features)
    z_train = standardiser.transform(train_features)
    z_val = standardiser.transform(val_features)

    best: LinearProbe | None = None
    for C in c_grid:
        model = LogisticRegression(C=C, max_iter=5000, solver="lbfgs")
        model.fit(z_train, train_labels)
        scores = z_val @ model.coef_.ravel() + float(model.intercept_[0])
        auroc = _auroc(val_labels, scores)
        # Ties resolve to the smaller C because the grid is ascending and the
        # comparison is strict.
        if best is None or auroc > best.val_auroc:
            best = LinearProbe(
                standardiser=standardiser,
                coef=model.coef_.ravel().copy(),
                intercept=float(model.intercept_[0]),
                C=float(C),
                val_auroc=float(auroc),
                n_train=int(len(train_labels)),
            )
    assert best is not None
    return best


class OriginalHead:
    """Step 6B's own ``EsmClassificationHead`` on cached CLS features.

    dropout -> dense(h, h) -> tanh -> dropout -> out_proj(h, 1), trained by SGD
    with Step 6B's frozen-system settings. Because the encoder is frozen and the
    only stochastic element (dropout) lives in the head, training on cached CLS
    features is equivalent to recomputing the encoder every epoch.
    """

    def __init__(self, hidden: int, dropout: float = 0.1, seed: int = 0):
        import torch
        from torch import nn

        torch.manual_seed(seed)
        self.torch = torch
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.history: list[dict] = []

    def fit(
        self,
        train_features: np.ndarray,
        train_labels: np.ndarray,
        val_features: np.ndarray,
        val_labels: np.ndarray,
        *,
        epochs: int = 40,
        batch_size: int = 32,
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        patience: int = 12,
        seed: int = 0,
    ) -> "OriginalHead":
        torch = self.torch
        generator = torch.Generator().manual_seed(seed)
        x = torch.tensor(np.asarray(train_features), dtype=torch.float32)
        y = torch.tensor(np.asarray(train_labels), dtype=torch.float32)
        xv = torch.tensor(np.asarray(val_features), dtype=torch.float32)
        optimiser = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        best_auroc, best_state, since = -np.inf, None, 0
        for epoch in range(epochs):
            self.net.train()
            order = torch.randperm(len(x), generator=generator)
            for start in range(0, len(x), batch_size):
                index = order[start : start + batch_size]
                optimiser.zero_grad()
                loss = loss_fn(self.net(x[index]).squeeze(-1), y[index])
                loss.backward()
                optimiser.step()
            self.net.eval()
            with torch.no_grad():
                val_scores = self.net(xv).squeeze(-1).numpy()
            auroc = _auroc(val_labels, val_scores)
            self.history.append({"epoch": epoch, "val_auroc": auroc})
            if auroc > best_auroc:
                best_auroc, since = auroc, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                since += 1
                if since >= patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.val_auroc = float(best_auroc)
        return self

    def proba(self, features: np.ndarray) -> np.ndarray:
        torch = self.torch
        self.net.eval()
        with torch.no_grad():
            z = self.net(torch.tensor(np.asarray(features), dtype=torch.float32)).squeeze(-1)
            return torch.sigmoid(z).numpy()
