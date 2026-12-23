"""A small transformer that reads the last few days hour by hour, trained on a graphics card.

The models in models.py see one row per target hour, with a handful of past loads picked by
hand. This one gets the whole recent sequence instead and has to work out for itself which
hours matter. One example is a window of hours around an issue time:

    |---------- context ----------|------ 40 hours ahead ------|
    load, weather, calendar        weather and calendar only

Every hour in it, past or ahead, also comes with the load 2 and 7 days before it.
It forecasts all 40 hours at once: from 9 AM on day D-1 to the end of day D, on the longest
(25-hour) day. Only the hours of day D are used. Loads go in, and forecasts come out, relative
to the average of the last 7 days before the issue time, so the model follows the level of
demand without having to learn it.

Training needs, in practice, a graphics card (requirements-gpu.txt); forecasting takes under a
second on any processor. Settings were chosen by experiments/transformer.py on months before
the test period. wnyload/train_transformer.py makes the file the live job uses.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from . import config
from .features import FEATURES

AHEAD = 40
WEEK = 168
CATEGORIES = {"hour": 24, "dow": 7}
NUMERIC = [f for f in FEATURES if f not in ("hour", "dow", "month") and not f.startswith("load_")]

PARAMS: dict = {"context": 72, "width": 128, "layers": 3, "dropout": 0.1, "steps": 2000, "starts": 3}


FORMAT = 1  # raise when a saved file from an older version would no longer fit the code


def issue_times(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """9 AM local time on the day before each (local, midnight) day, in UTC."""
    wall = days - pd.Timedelta(days=1) + pd.Timedelta(hours=config.ISSUE_HOUR)
    return wall.tz_localize(config.LOCAL_TZ).tz_convert("UTC")


class Block(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * width, width))

    def forward(self, x, mask):
        n, t, w = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(n, t, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + F.dropout(self.out(a.transpose(1, 2).reshape(n, t, w)), self.dropout, self.training)
        return x + F.dropout(self.mlp(self.norm2(x)), self.dropout, self.training)


class Net(nn.Module):
    def __init__(self, inputs: int, context: int, width: int, layers: int, dropout: float, heads: int = 8):
        super().__init__()
        self.numbers = nn.Linear(inputs, width)
        self.embed = nn.ModuleList(nn.Embedding(n, width) for n in CATEGORIES.values())
        self.position = nn.Parameter(torch.randn(context + AHEAD, width) * 0.02)
        self.blocks = nn.ModuleList(Block(width, heads, dropout) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(width), nn.Linear(width, 1)

    def forward(self, numbers, categories, mask=None):
        x = self.numbers(numbers) + self.position + sum(e(categories[..., i]) for i, e in enumerate(self.embed))
        for block in self.blocks:
            x = block(x, mask)
        return self.head(self.norm(x[:, -AHEAD:])).squeeze(-1)


class Transformer:
    """fit(table), then predict(table, days); `table` comes from features.build_table.

    How well one network does depends partly on its random start, so the forecast is the average
    of `starts` networks that differ only in that.
    """

    def __init__(self, context: int, width: int, layers: int, dropout: float, steps: int,
                 starts: int = 1, lr: float = 1e-3, batch: int = 128, seed: int = 0, device: str = "cuda"):
        self.context, self.width, self.layers, self.dropout = context, width, layers, dropout
        self.steps, self.starts, self.lr, self.batch = steps, starts, lr, batch
        self.seed, self.device = seed, device

    def _load_onto_device(self, table: pd.DataFrame) -> dict[str, torch.Tensor]:
        if not (table.index[1:] - table.index[:-1] == pd.Timedelta(hours=1)).all():
            raise ValueError("the table needs one row for every hour")
        z = (table[NUMERIC].to_numpy(dtype=np.float64) - self.mean) / self.std
        load = table["load_mw"].to_numpy(dtype=np.float64)
        return {"numbers": torch.tensor(np.nan_to_num(z), dtype=torch.float32, device=self.device),
                "categories": torch.tensor(table[list(CATEGORIES)].to_numpy(dtype=np.int64), device=self.device),
                "load": torch.tensor(load / self.scale, dtype=torch.float32, device=self.device)}

    def _windows(self, data, issue: torch.Tensor):
        """Inputs for windows whose first unknown hour is row `issue`, and the level to add back."""
        load, first = data["load"], -self.context
        offsets = torch.arange(first, AHEAD, device=self.device)
        rows = issue[:, None] + offsets
        past = load[issue[:, None] + torch.arange(-WEEK, 0, device=self.device)]
        level = past.nanmean(1, keepdim=True)

        def relative(hours_back: int, visible=None):
            values = load[rows - hours_back] - level
            missing = values.isnan() if visible is None else values.isnan() | ~visible
            return values.masked_fill(missing, 0.0), missing.float()

        # Loads from the issue time on are blanked out here. The same hour 2 and 7 days earlier
        # is always known: no window reaches 48 hours ahead.
        channels = [*relative(0, (offsets < 0).expand_as(rows)), *relative(48), *relative(WEEK)]
        numbers = torch.cat([data["numbers"][rows], torch.stack(channels, -1)], -1)
        return numbers, data["categories"][rows], level

    def fit(self, table: pd.DataFrame) -> "Transformer":
        v = table[NUMERIC].to_numpy(dtype=np.float64)
        self.mean, self.std = np.nanmean(v, axis=0), np.nanstd(v, axis=0) + 1e-9
        self.scale = float(np.nanstd(table["load_mw"]))
        data = self._load_onto_device(table)
        self.nets = [self._train(data, len(table), self.seed + i) for i in range(self.starts)]
        return self

    def _train(self, data: dict[str, torch.Tensor], hours: int, seed: int) -> Net:
        torch.manual_seed(seed)
        net = Net(len(NUMERIC) + 6, self.context, self.width, self.layers, self.dropout).to(self.device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=0.01)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=self.steps, pct_start=0.1)
        ahead = torch.arange(AHEAD, device=self.device)
        net.train()
        for _ in range(self.steps):
            # Any hour can serve as the issue time in training, which gives 24 times the examples
            issue = torch.randint(self.context + WEEK, hours - AHEAD + 1, (self.batch,), device=self.device)
            numbers, categories, level = self._windows(data, issue)
            target = data["load"][issue[:, None] + ahead] - level
            known = ~target.isnan()
            opt.zero_grad()
            with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                out = net(numbers, categories)
            loss = F.huber_loss(out.float()[known], target[known], delta=0.25)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            plan.step()
        return net.eval()

    @torch.no_grad()
    def predict(self, table: pd.DataFrame, days: pd.DatetimeIndex) -> pd.Series:
        """Forecast every hour of the given local days, each issued at 9 AM the day before."""
        data = self._load_onto_device(table)
        first = table.index.get_indexer(issue_times(days))
        if (first < self.context + WEEK).any():
            raise ValueError("not enough history before the first day")
        day = table.index.tz_convert(config.LOCAL_TZ).tz_localize(None).normalize()
        out = []
        for i in range(0, len(days), 64):
            issue = torch.tensor(first[i:i + 64], device=self.device)
            rows = first[i:i + 64, None] + np.arange(AHEAD)
            # Hide the hours after day D (all but the longest days have some): in real use their
            # weather would come from a later forecast than the rest.
            late = day.to_numpy()[rows] > days.to_numpy()[i:i + 64, None]
            visible = torch.ones(len(rows), self.context + AHEAD, dtype=torch.bool, device=self.device)
            visible[:, self.context:] = torch.tensor(~late, device=self.device)
            numbers, categories, level = self._windows(data, issue)
            numbers = numbers.masked_fill(~visible[..., None], 0.0)
            mask = visible[:, None, None, :]
            pred = torch.stack([net(numbers, categories, mask) for net in self.nets]).mean(0).float() + level
            wanted = day.to_numpy()[rows] == days.to_numpy()[i:i + 64, None]
            out.append(pd.Series(pred.cpu().numpy()[wanted].astype(float) * self.scale, table.index[rows[wanted]]))
        return pd.concat(out)

    def save(self, path: Path, trained_through: pd.Timestamp) -> None:
        """Everything `load` needs to forecast, on any machine: no training data is included."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "format": FORMAT, "features": NUMERIC, "trained_through": trained_through.isoformat(),
            "params": {"context": self.context, "width": self.width, "layers": self.layers,
                       "dropout": self.dropout, "steps": self.steps, "starts": self.starts},
            "mean": torch.tensor(self.mean), "std": torch.tensor(self.std), "scale": self.scale,
            "nets": [{k: v.cpu() for k, v in net.state_dict().items()} for net in self.nets]}, path)

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> "Transformer":
        saved = torch.load(path, map_location=device, weights_only=True)
        if saved["format"] != FORMAT or saved["features"] != NUMERIC:
            raise ValueError(f"{path.name} was trained with a different version of the code; train it again")
        model = cls(**saved["params"], device=device)
        model.mean, model.std, model.scale = saved["mean"].cpu().numpy(), saved["std"].cpu().numpy(), saved["scale"]
        model.trained_through = pd.Timestamp(saved["trained_through"])
        model.nets = []
        for weights in saved["nets"]:
            net = Net(len(NUMERIC) + 6, model.context, model.width, model.layers, model.dropout)
            net.load_state_dict(weights)
            model.nets.append(net.to(device).eval())
        return model
