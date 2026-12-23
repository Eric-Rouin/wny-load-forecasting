"""Every model type in the comparison, behind one interface: make(name).fit(X, y).predict(X).

X always holds exactly features.FEATURES, so no model gets information another doesn't. What
differs is how each has to be fed: trees take the table as it is, while the linear model and
the neural network need scaled inputs and a stand-in for missing values.

  linear    ridge regression, one per hour of the day
  forest    random forest (scikit-learn)
  xgboost   gradient boosting
  lightgbm  gradient boosting; the model the live site uses
  neural    feed-forward neural network (PyTorch)

XGBoost and PyTorch are only needed for this comparison (requirements-models.txt), so they are
imported when used. PARAMS were chosen by experiments/model_comparison.py on months from
November 2022 to August 2024, before the test period.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FEATURES

CATEGORIES = {"hour": 24, "dow": 7, "month": 13}  # number of possible values
NUMERIC = [f for f in FEATURES if f not in CATEGORIES]

PARAMS: dict[str, dict] = {
    "linear": {"alpha": 1.0},
    "forest": {"max_features": 0.5, "min_samples_leaf": 3},
    "xgboost": {"learning_rate": 0.03, "max_leaves": 127, "min_child_weight": 100},
    "lightgbm": {"learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 40},
    "neural": {"width": 256, "epochs": 15, "dropout": 0.1},
}


class HourlyRidge:
    """24 ridge regressions, one per hour, so each hour gets its own response to the weather.

    A straight line can't bend, so the known curves in demand are supplied as extra columns:
    squared heating and cooling degrees, and sunlight that counts for more each year.
    """

    def __init__(self, alpha: float):
        self.alpha = alpha

    def _design(self, X: pd.DataFrame) -> pd.DataFrame:
        d = X[NUMERIC].copy()
        for i in range(1, 7):
            d[f"dow_{i}"] = (X["dow"] == i).astype(float)
        d["hdd2"], d["cdd2"] = X["hdd"] ** 2, X["cdd"] ** 2
        d["cdd_mean"] = (X["temp_mean_24h"] - 18.3).clip(lower=0)
        d["humid_heat"] = X["cdd"] * X["dew_point_2m"].clip(lower=0)
        d["sun_x_years"] = X["shortwave_radiation"] * X["years"]
        d["doy_sin2"] = 2 * X["doy_sin"] * X["doy_cos"]
        d["doy_cos2"] = X["doy_cos"] ** 2 - X["doy_sin"] ** 2
        return d

    def fit(self, X, y):
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        D, self.by_hour = self._design(X), {}
        for h in range(24):
            rows = (X["hour"] == h).to_numpy()
            # keep_empty_features: "same hour yesterday" is never known for most hours
            self.by_hour[h] = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                            StandardScaler(), Ridge(alpha=self.alpha)).fit(D[rows], y[rows])
        return self

    def predict(self, X):
        D, out = self._design(X), np.empty(len(X))
        for h in X["hour"].unique():
            rows = (X["hour"] == h).to_numpy()
            out[rows] = self.by_hour[h].predict(D[rows])
        return out


class NeuralNet:
    """Hour, weekday and month as learned vectors, joined with the scaled numbers, then 3 layers.

    Three ways to help it follow slow changes in demand (experiments/demand_drift.py):
      change        predict the difference from recent load at the same hour (the mean of 2 and
                    7 days earlier) and see the other loads relative to it, never the level
      half_life     in training, an hour this many years old counts half as much as a new one
      extra_epochs  finish with this many gentle passes over the last year only
    """

    def __init__(self, width: int, epochs: int, dropout: float, lr: float = 2e-3, batch: int = 512, seed: int = 0,
                 change: bool = False, half_life: float | None = None, extra_epochs: int = 0):
        self.width, self.epochs, self.dropout = width, epochs, dropout
        self.lr, self.batch, self.seed = lr, batch, seed
        self.change, self.half_life, self.extra_epochs = change, half_life, extra_epochs

    def _split(self, X) -> tuple[np.ndarray, np.ndarray]:
        """The numeric inputs, and the recent load to add back to each prediction (or 0)."""
        v = X[NUMERIC].to_numpy(dtype=np.float64)
        if not self.change:
            return v, np.zeros(len(X))
        recent = X[["load_same_hour_d2", "load_same_hour_d7"]].mean(axis=1).to_numpy()
        loads = [i for i, f in enumerate(NUMERIC) if f.startswith("load_")]
        v[:, loads] -= recent[:, None]
        return v, recent

    def _inputs(self, X, v):
        import torch
        z = np.nan_to_num((v - self.mean) / self.std)  # missing becomes the average...
        z = np.hstack([z, np.isnan(v[:, self.gaps]).astype(float)])  # ...plus a flag saying so
        return (torch.tensor(X[list(CATEGORIES)].to_numpy(dtype=np.int64)), torch.tensor(z, dtype=torch.float32))

    def fit(self, X, y):
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        v, recent = self._split(X)
        usable = ~np.isnan(recent)  # only the very first days have no recent load
        X, y, v = X[usable], np.asarray(y)[usable] - recent[usable], v[usable]
        self.mean, self.std = np.nanmean(v, axis=0), np.nanstd(v, axis=0) + 1e-9
        self.gaps = np.isnan(v).any(axis=0)
        self.y_mean, self.y_std = float(np.mean(y)), float(np.std(y))
        cats, nums = self._inputs(X, v)
        target = torch.tensor((y - self.y_mean) / self.y_std, dtype=torch.float32)
        age = X["years"].max() - X["years"].to_numpy()
        weight = 0.5 ** (age / self.half_life) if self.half_life else np.ones(len(age))
        weight = torch.tensor(weight / weight.mean(), dtype=torch.float32)

        class Net(nn.Module):
            def __init__(net):
                super().__init__()
                net.emb = nn.ModuleList(nn.Embedding(n, 8) for n in CATEGORIES.values())
                layers, size = [], 8 * len(CATEGORIES) + nums.shape[1]
                for w in (self.width, self.width, self.width // 2):
                    layers += [nn.Linear(size, w), nn.SiLU(), nn.Dropout(self.dropout)]
                    size = w
                net.body = nn.Sequential(*layers, nn.Linear(size, 1))

            def forward(net, c, x):
                return net.body(torch.cat([e(c[:, i]) for i, e in enumerate(net.emb)] + [x], 1)).squeeze(1)

        self.net = Net()
        loss_fn = nn.HuberLoss(delta=0.5, reduction="none")  # less swayed by freak hours than squared error

        def train(rows, epochs, lr):
            opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-3)
            steps = epochs * -(-len(rows) // self.batch)
            plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
            for _ in range(epochs):
                for pick in rows[torch.randperm(len(rows))].split(self.batch):
                    opt.zero_grad()
                    (loss_fn(self.net(cats[pick], nums[pick]), target[pick]) * weight[pick]).mean().backward()
                    opt.step()
                    plan.step()

        self.net.train()
        train(torch.arange(len(target)), self.epochs, self.lr)
        if self.extra_epochs:
            train(torch.tensor(np.flatnonzero(age < 1)), self.extra_epochs, self.lr / 5)
        self.net.eval()
        return self

    def predict(self, X):
        import torch
        v, recent = self._split(X)
        with torch.no_grad():
            return self.net(*self._inputs(X, v)).numpy().astype(float) * self.y_std + self.y_mean + recent


def make(name: str, threads: int = 1, **overrides):
    p = {**PARAMS[name], **overrides}
    if name == "linear":
        return HourlyRidge(**p)
    if name == "forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=200, max_samples=0.6, random_state=0, n_jobs=threads, **p)
    if name == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=600, grow_policy="lossguide", max_depth=0, tree_method="hist",
                            subsample=0.8, colsample_bytree=0.8, random_state=0, n_jobs=threads, **p)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=600, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                             random_state=0, verbose=-1, n_jobs=threads, **p)
    if name == "neural":
        import torch
        torch.set_num_threads(threads)
        return NeuralNet(**p)
    raise ValueError(name)
