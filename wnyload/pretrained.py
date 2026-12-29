"""Chronos-2, a large model trained on many other time series, then fine-tuned on this one.

Amazon's Chronos-2 (120 million parameters, October 2025) forecasts by reading the recent past: here
CONTEXT hours of load, with the weather and calendar beside them, and the weather forecast for the
hours ahead. experiments/pretrained.py chose the settings on months before the test period.

Fine-tuning needs a graphics card (wnyload/train_models.py); forecasting a day takes a few seconds on
any processor. The fine-tuned weights are too large for the repository, so models/chronos-2.json says
where to download them and what their checksum is, and the daily job fetches them when they change.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import config
from .transformer import issue_times

INPUTS = [*config.WEATHER_VARS, "temp_mean_24h", "is_weekend", "holiday", "hdd", "cdd", "doy_sin", "doy_cos", "hour", "dow"]
CONTEXT = 2048  # hours, about 12 weeks
AHEAD = 40  # from 9 AM to the end of the next day, on the longest (25-hour) day
SETTINGS = {"learning_rate": 3e-5, "num_steps": 500}
# One window at a time, 8 to a step: all at once needs more memory than a 20 GB card has to spare.
# tf32 is for NVIDIA cards only.
TRAINING = {"context_length": CONTEXT, "batch_size": 16, "gradient_accumulation_steps": 8, "tf32": False}
RELEASES = "https://github.com/Eric-Rouin/wny-load-forecasting/releases/download"
WEIGHTS = "chronos-2.safetensors"


def load(folder: Path, device: str = "cpu"):
    """The model in `folder` (config.json and model.safetensors)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # everything it needs is in the folder
    import torch
    from chronos import Chronos2Pipeline
    model = Chronos2Pipeline.from_pretrained(str(folder), device_map=device, dtype=torch.float32)
    model.model.eval()
    return model


def predict(model, table: pd.DataFrame, days: pd.DatetimeIndex, inputs: list[str] = INPUTS, context: int = CONTEXT) -> pd.Series:
    """The median forecast for every hour of the given local days, each issued at 9 AM the day before."""
    load_mw = table["load_mw"].to_numpy(np.float32)
    beside = {c: table[c].to_numpy(np.float32) for c in inputs}
    first = table.index.get_indexer(issue_times(days))
    if (first < 0).any():
        raise ValueError("the table doesn't reach back to the issue time")
    # The end of the day is 38, 39 or 40 hours after the issue time: clocks change on some days
    end = table.index.searchsorted((days + pd.Timedelta(days=1)).tz_localize(config.LOCAL_TZ).tz_convert("UTC"))
    day = table.index.tz_convert(config.LOCAL_TZ).tz_localize(None).normalize()
    out = []
    for ahead in np.unique(end - first):
        chosen = np.flatnonzero(end - first == ahead)
        for part in np.array_split(chosen, max(1, len(chosen) // 32)):
            jobs = []
            for i in first[part]:
                past, future = slice(max(0, i - context), i), slice(i, i + ahead)
                job = {"target": load_mw[past]}
                if inputs:
                    job["past_covariates"] = {c: v[past] for c, v in beside.items()}
                    job["future_covariates"] = {c: v[future] for c, v in beside.items()}
                jobs.append(job)
            _, median = model.predict_quantiles(jobs, prediction_length=int(ahead), quantile_levels=[0.5], batch_size=128)
            for i, wanted_day, values in zip(first[part], days[part], median):
                wanted = day[i:i + ahead] == wanted_day
                out.append(pd.Series(values[0].numpy()[wanted].astype(float), table.index[i:i + ahead][wanted]))
    return pd.concat(out).sort_index()


def fine_tune(table: pd.DataFrame, scratch: Path, inputs: list[str] = INPUTS, settings: dict = SETTINGS):
    """A copy of the original that has also trained on this table, on windows that start at any hour.

    Needs a graphics card, and `scratch` needs room for a temporary copy.
    """
    import torch
    from chronos.chronos2.preprocess import from_list_of_dicts
    from transformers import TrainerCallback

    np.random.seed(0)
    torch.manual_seed(0)
    known = table[table[["load_mw", *inputs]].notna().all(axis=1).idxmax():]  # the first hours lack a 24-hour mean
    if known[inputs].isna().any(axis=None):  # gaps in the load are fine, Chronos-2 skips them
        raise ValueError("the training table has gaps in its inputs")
    series = from_list_of_dicts([{"target": known["load_mw"].to_numpy(np.float32),
                                  "past_covariates": {c: known[c].to_numpy(np.float32) for c in inputs},
                                  "future_covariates": {c: None for c in inputs}}], prediction_length=AHEAD)
    original = load(config.CHRONOS_ORIGINAL, "cuda")

    class FreeMemory(TrainerCallback):
        def on_train_begin(self, *args, **kwargs):
            original.model.to("meta")  # training has its own copy

        def on_train_end(self, *args, model, optimizer, **kwargs):
            optimizer.state.clear()
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as folder:  # it insists on saving a copy
        tuned = original.fit(series, prediction_length=AHEAD, min_past=512, output_dir=folder, callbacks=[FreeMemory()],
                             remove_printer_callback=True, disable_tqdm=True, **TRAINING, **settings)
    tuned.model.eval()
    return tuned


# ---- The fine-tuned file the live job uses ----

def _checksum(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _folder(about: dict) -> Path:
    return config.CHRONOS_FILES / f"chronos-2-{about['sha256'][:12]}"


def about() -> dict:
    return json.loads(config.CHRONOS.read_text(encoding="utf-8"))


def trained_through() -> pd.Timestamp:
    return pd.Timestamp(about()["trained_through"])


def save(model, end: pd.Timestamp, made: date) -> Path:
    """Write the weights, at half precision, and models/chronos-2.json. Returns the file to publish."""
    import torch
    from safetensors.torch import save_file

    config.CHRONOS_FILES.mkdir(parents=True, exist_ok=True)
    new = config.CHRONOS_FILES / "new.safetensors"
    save_file({k: v.detach().to("cpu", torch.float16).contiguous() for k, v in model.model.state_dict().items()},
              new, metadata={"format": "pt"})
    details = {"trained_through": end.isoformat(), "url": f"{RELEASES}/chronos-2-{made}/{WEIGHTS}",
               "sha256": _checksum(new), "bytes": new.stat().st_size,
               "config": json.loads((config.CHRONOS_ORIGINAL / "config.json").read_text(encoding="utf-8"))}
    _put(new, details)
    config.CHRONOS.write_text(json.dumps(details, indent=1) + "\n", encoding="utf-8")
    return _folder(details) / "model.safetensors"


def _put(weights: Path, details: dict) -> None:
    folder = _folder(details)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(details["config"]), encoding="utf-8")
    os.replace(weights, folder / "model.safetensors")  # last, so a folder with this file is complete


def fetch() -> Path:
    """The folder with the fine-tuned model, downloaded first if this computer doesn't have it yet."""
    details = about()
    folder = _folder(details)
    if (folder / "model.safetensors").exists():
        return folder
    print(f"  downloading the fine-tuned Chronos-2 ({details['bytes'] / 1e6:.0f} MB)")
    config.CHRONOS_FILES.mkdir(parents=True, exist_ok=True)
    part = config.CHRONOS_FILES / "download.part"
    with requests.get(details["url"], stream=True, timeout=60) as answer:
        answer.raise_for_status()
        with part.open("wb") as f:
            for chunk in answer.iter_content(1 << 20):
                f.write(chunk)
    if _checksum(part) != details["sha256"]:
        part.unlink()
        raise ValueError("the downloaded Chronos-2 file is damaged or not the expected one")
    _put(part, details)
    return folder
