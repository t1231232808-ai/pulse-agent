from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, periodogram


@dataclass
class ChannelMetrics:
    channel: str
    mean: float
    std: float
    amplitude_range: float
    peak_count: int
    heart_rate_bpm: float
    dominant_frequency_hz: float
    peak_interval_std: float
    missing_ratio: float
    quality_score: float


@dataclass
class AnalysisConfig:
    low_cut_hz: float = 0.5
    high_cut_hz: float = 8.0
    filter_order: int = 3
    peak_min_distance_seconds: float = 0.4
    peak_height_scale: float = 0.3


def bandpass_filter(
    signal: np.ndarray,
    sampling_rate_hz: float,
    low_cut_hz: float = 0.5,
    high_cut_hz: float = 8.0,
    filter_order: int = 3,
) -> np.ndarray:
    nyquist = 0.5 * sampling_rate_hz
    low = max(low_cut_hz / nyquist, 1e-6)
    high = min(high_cut_hz / nyquist, 0.99)
    if low >= high:
        raise ValueError("Invalid filter range: low_cut_hz must be smaller than high_cut_hz.")
    b, a = butter(N=filter_order, Wn=[low, high], btype="bandpass")
    return filtfilt(b, a, signal)


def preprocess_channel(values: pd.Series, sampling_rate_hz: float, config: AnalysisConfig | None = None) -> np.ndarray:
    config = config or AnalysisConfig()
    numeric = values.interpolate(limit_direction="both").to_numpy(dtype=float)
    centered = numeric - np.mean(numeric)
    return bandpass_filter(
        centered,
        sampling_rate_hz,
        low_cut_hz=config.low_cut_hz,
        high_cut_hz=config.high_cut_hz,
        filter_order=config.filter_order,
    )


def analyze_channel(
    name: str,
    values: pd.Series,
    sampling_rate_hz: float,
    config: AnalysisConfig | None = None,
) -> ChannelMetrics:
    config = config or AnalysisConfig()
    raw = values.to_numpy(dtype=float)
    missing_ratio = float(np.isnan(raw).sum() / raw.size)
    processed = preprocess_channel(values, sampling_rate_hz, config=config)

    std = float(np.std(processed))
    amplitude_range = float(np.ptp(processed))

    min_distance = max(int(config.peak_min_distance_seconds * sampling_rate_hz), 1)
    height = np.mean(processed) + config.peak_height_scale * std
    peaks, _ = find_peaks(processed, distance=min_distance, height=height)

    duration_seconds = raw.size / sampling_rate_hz if sampling_rate_hz > 0 else 0.0
    heart_rate_bpm = float(len(peaks) * 60.0 / duration_seconds) if duration_seconds > 0 else 0.0

    if len(peaks) >= 2:
        peak_intervals = np.diff(peaks) / sampling_rate_hz
        peak_interval_std = float(np.std(peak_intervals))
    else:
        peak_interval_std = float("inf")

    frequencies, powers = periodogram(processed, fs=sampling_rate_hz)
    if len(frequencies) > 1:
        mask = (frequencies >= 0.5) & (frequencies <= 3.5)
        if np.any(mask):
            dominant_frequency_hz = float(frequencies[mask][np.argmax(powers[mask])])
        else:
            dominant_frequency_hz = 0.0
    else:
        dominant_frequency_hz = 0.0

    stability_score = 1.0 / (1.0 + peak_interval_std) if np.isfinite(peak_interval_std) else 0.0
    frequency_score = min(dominant_frequency_hz / 2.0, 1.0)
    amplitude_score = min(amplitude_range / 5.0, 1.0)
    completeness_score = 1.0 - missing_ratio
    quality_score = 100.0 * (
        0.35 * stability_score
        + 0.25 * frequency_score
        + 0.25 * amplitude_score
        + 0.15 * completeness_score
    )

    return ChannelMetrics(
        channel=name,
        mean=float(np.mean(processed)),
        std=std,
        amplitude_range=amplitude_range,
        peak_count=int(len(peaks)),
        heart_rate_bpm=heart_rate_bpm,
        dominant_frequency_hz=dominant_frequency_hz,
        peak_interval_std=peak_interval_std if np.isfinite(peak_interval_std) else 999.0,
        missing_ratio=missing_ratio,
        quality_score=quality_score,
    )


def detect_peaks(values: pd.Series, sampling_rate_hz: float, config: AnalysisConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    config = config or AnalysisConfig()
    processed = preprocess_channel(values, sampling_rate_hz, config=config)
    std = float(np.std(processed))
    min_distance = max(int(config.peak_min_distance_seconds * sampling_rate_hz), 1)
    height = np.mean(processed) + config.peak_height_scale * std
    peaks, _ = find_peaks(processed, distance=min_distance, height=height)
    return processed, peaks


def summarize_channels(
    channels: pd.DataFrame,
    sampling_rate_hz: float,
    config: AnalysisConfig | None = None,
) -> pd.DataFrame:
    config = config or AnalysisConfig()
    metrics = [
        asdict(analyze_channel(name, channels[name], sampling_rate_hz, config=config))
        for name in channels.columns
    ]
    summary = pd.DataFrame(metrics)
    return summary.sort_values(by="quality_score", ascending=False).reset_index(drop=True)


def run_experiment_search(channels: pd.DataFrame, sampling_rate_hz: float) -> pd.DataFrame:
    candidate_configs = [
        AnalysisConfig(
            low_cut_hz=low_cut_hz,
            high_cut_hz=high_cut_hz,
            peak_min_distance_seconds=min_distance,
            peak_height_scale=height_scale,
        )
        for low_cut_hz, high_cut_hz, min_distance, height_scale in product(
            [0.3, 0.5, 0.7],
            [5.0, 8.0],
            [0.35, 0.4, 0.45],
            [0.2, 0.3, 0.4],
        )
    ]

    rows: list[dict[str, float | str]] = []
    for index, config in enumerate(candidate_configs, start=1):
        summary = summarize_channels(channels, sampling_rate_hz, config=config)
        top_row = summary.iloc[0]
        mean_quality = float(summary["quality_score"].mean())
        stable_channels = int((summary["heart_rate_bpm"].between(45, 120)).sum())
        objective = 0.6 * float(top_row["quality_score"]) + 0.3 * mean_quality + 0.1 * stable_channels
        rows.append(
            {
                "experiment_id": f"exp_{index:02d}",
                "low_cut_hz": config.low_cut_hz,
                "high_cut_hz": config.high_cut_hz,
                "peak_min_distance_seconds": config.peak_min_distance_seconds,
                "peak_height_scale": config.peak_height_scale,
                "best_channel": str(top_row["channel"]),
                "best_quality_score": float(top_row["quality_score"]),
                "best_heart_rate_bpm": float(top_row["heart_rate_bpm"]),
                "mean_quality_score": mean_quality,
                "stable_channel_count": stable_channels,
                "objective_score": objective,
            }
        )

    return pd.DataFrame(rows).sort_values(by="objective_score", ascending=False).reset_index(drop=True)


def config_from_row(row: pd.Series) -> AnalysisConfig:
    return AnalysisConfig(
        low_cut_hz=float(row["low_cut_hz"]),
        high_cut_hz=float(row["high_cut_hz"]),
        peak_min_distance_seconds=float(row["peak_min_distance_seconds"]),
        peak_height_scale=float(row["peak_height_scale"]),
    )


def get_best_experiment_config(channels: pd.DataFrame, sampling_rate_hz: float) -> tuple[AnalysisConfig, pd.DataFrame]:
    experiments = run_experiment_search(channels, sampling_rate_hz)
    best_config = config_from_row(experiments.iloc[0])
    return best_config, experiments


def analyze_channel_similarity(
    channels: pd.DataFrame,
    sampling_rate_hz: float,
    selected_channels: list[str],
    config: AnalysisConfig | None = None,
) -> pd.DataFrame:
    config = config or AnalysisConfig()
    valid_channels = [channel for channel in selected_channels if channel in channels.columns]
    if len(valid_channels) < 2:
        raise ValueError("Need at least two valid channels for similarity analysis.")

    processed_map = {
        channel: preprocess_channel(channels[channel], sampling_rate_hz, config=config)
        for channel in valid_channels
    }
    processed_frame = pd.DataFrame(processed_map)
    corr = processed_frame.corr(method="pearson")

    rows: list[dict[str, float | str]] = []
    for idx, left in enumerate(valid_channels):
        for right in valid_channels[idx + 1 :]:
            similarity = float(corr.loc[left, right])
            rows.append(
                {
                    "left_channel": left,
                    "right_channel": right,
                    "pearson_similarity": similarity,
                    "abs_similarity": abs(similarity),
                }
            )

    return pd.DataFrame(rows).sort_values(by="abs_similarity", ascending=False).reset_index(drop=True)
