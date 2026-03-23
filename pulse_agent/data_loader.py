from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class PulseDataset:
    sheet_name: str
    time: np.ndarray
    channels: pd.DataFrame
    sampling_rate_hz: float
    duration_seconds: float


def infer_sampling_rate(time_values: np.ndarray) -> float:
    deltas = np.diff(time_values)
    valid_deltas = deltas[deltas > 0]
    if valid_deltas.size == 0:
        raise ValueError("Cannot infer sampling rate from the time column.")
    median_delta = float(np.median(valid_deltas))
    return 1.0 / median_delta


def load_pulse_workbook(path: str | Path) -> PulseDataset:
    workbook_path = Path(path)
    if not workbook_path.exists():
        raise FileNotFoundError(f"Workbook not found: {workbook_path}")

    frame = pd.read_excel(workbook_path)
    if frame.shape[1] < 2:
        raise ValueError("Expected one time column and at least one signal channel.")

    time_col = frame.columns[0]
    channel_cols = list(frame.columns[1:])

    clean = frame[[time_col, *channel_cols]].dropna(how="all").copy()
    clean[time_col] = pd.to_numeric(clean[time_col], errors="coerce")
    clean[channel_cols] = clean[channel_cols].apply(pd.to_numeric, errors="coerce")
    clean = clean.dropna(subset=[time_col]).reset_index(drop=True)

    time_values = clean[time_col].to_numpy(dtype=float)
    sampling_rate_hz = infer_sampling_rate(time_values)
    duration_seconds = float(time_values[-1] - time_values[0]) if len(time_values) > 1 else 0.0

    return PulseDataset(
        sheet_name="13",
        time=time_values,
        channels=clean[channel_cols],
        sampling_rate_hz=sampling_rate_hz,
        duration_seconds=duration_seconds,
    )
