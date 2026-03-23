from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pulse_agent.data_loader import PulseDataset
from pulse_agent.signal_tools import AnalysisConfig, detect_peaks, preprocess_channel


def _normalize_signal(values: np.ndarray) -> np.ndarray:
    std = float(np.std(values))
    if std < 1e-8:
        return values - float(np.mean(values))
    return (values - float(np.mean(values))) / std


def build_top_channel_figure(dataset: PulseDataset, summary: pd.DataFrame, top_k: int = 4):
    top_channels = summary.head(top_k)["channel"].tolist()
    fig, axes = plt.subplots(len(top_channels), 1, figsize=(12, 2.5 * len(top_channels)), sharex=True)
    if len(top_channels) == 1:
        axes = [axes]

    for axis, channel in zip(axes, top_channels):
        axis.plot(dataset.time, dataset.channels[channel], linewidth=0.9, color="#4C78A8")
        axis.set_title(channel)
        axis.set_ylabel("Amplitude")
        axis.grid(alpha=0.2)

    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    return fig


def build_selected_channel_figure(
    dataset: PulseDataset,
    channels: Sequence[str],
    window_start_seconds: float = 0.0,
    window_duration_seconds: float | None = None,
):
    valid_channels = [channel for channel in channels if channel in dataset.channels.columns]
    if not valid_channels:
        raise ValueError("No valid channels to plot.")

    if window_duration_seconds is None:
        mask = np.ones_like(dataset.time, dtype=bool)
    else:
        window_end_seconds = min(window_start_seconds + window_duration_seconds, float(dataset.time[-1]))
        mask = (dataset.time >= window_start_seconds) & (dataset.time <= window_end_seconds)

    time_window = dataset.time[mask]
    fig, axes = plt.subplots(len(valid_channels), 1, figsize=(12, 2.8 * len(valid_channels)), sharex=True)
    if len(valid_channels) == 1:
        axes = [axes]

    palette = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]
    for index, (axis, channel) in enumerate(zip(axes, valid_channels)):
        axis.plot(time_window, dataset.channels[channel].to_numpy(dtype=float)[mask], linewidth=1.0, color=palette[index % len(palette)])
        axis.set_title(channel)
        axis.set_ylabel("Amplitude")
        axis.grid(alpha=0.2)

    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    return fig


def build_channel_overlay_figure(
    dataset: PulseDataset,
    channels: Sequence[str],
    sampling_rate_hz: float,
    config: AnalysisConfig | None = None,
    window_start_seconds: float = 0.0,
    window_duration_seconds: float = 10.0,
):
    valid_channels = [channel for channel in channels if channel in dataset.channels.columns]
    if len(valid_channels) < 2:
        raise ValueError("Need at least two valid channels for overlay plotting.")

    config = config or AnalysisConfig()
    window_end_seconds = min(window_start_seconds + window_duration_seconds, float(dataset.time[-1]))
    mask = (dataset.time >= window_start_seconds) & (dataset.time <= window_end_seconds)
    time_window = dataset.time[mask]

    fig, axis = plt.subplots(1, 1, figsize=(12, 4.6))
    palette = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]

    for index, channel in enumerate(valid_channels):
        processed = preprocess_channel(dataset.channels[channel], sampling_rate_hz, config=config)
        normalized = _normalize_signal(processed[mask])
        axis.plot(time_window, normalized, linewidth=1.1, label=channel, color=palette[index % len(palette)])

    axis.set_title("Normalized Channel Overlay")
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Normalized amplitude")
    axis.grid(alpha=0.2)
    axis.legend(loc="upper right", ncols=min(3, len(valid_channels)))
    fig.tight_layout()
    return fig


def build_windowed_comparison_figure(
    dataset: PulseDataset,
    summary: pd.DataFrame,
    config: AnalysisConfig,
    top_k: int = 2,
    window_start_seconds: float = 0.0,
    window_duration_seconds: float = 10.0,
):
    top_channels = summary.head(top_k)["channel"].tolist()
    rows = len(top_channels) * 2
    fig, axes = plt.subplots(rows, 1, figsize=(12, 2.4 * rows), sharex=True)
    if rows == 1:
        axes = [axes]

    window_end_seconds = min(window_start_seconds + window_duration_seconds, float(dataset.time[-1]))
    mask = (dataset.time >= window_start_seconds) & (dataset.time <= window_end_seconds)
    time_window = dataset.time[mask]

    for index, channel in enumerate(top_channels):
        raw_axis = axes[index * 2]
        processed_axis = axes[index * 2 + 1]

        raw_values = dataset.channels[channel].to_numpy(dtype=float)
        processed_values, peaks = detect_peaks(dataset.channels[channel], dataset.sampling_rate_hz, config=config)

        raw_axis.plot(time_window, raw_values[mask], linewidth=0.9, color="#4C78A8")
        raw_axis.set_title(f"{channel} - Raw")
        raw_axis.set_ylabel("Raw")
        raw_axis.grid(alpha=0.2)

        processed_axis.plot(time_window, processed_values[mask], linewidth=1.0, color="#F58518")
        visible_peak_indices = peaks[(dataset.time[peaks] >= window_start_seconds) & (dataset.time[peaks] <= window_end_seconds)]
        if len(visible_peak_indices) > 0:
            processed_axis.scatter(
                dataset.time[visible_peak_indices],
                processed_values[visible_peak_indices],
                s=20,
                color="#E45756",
                label="Peaks",
                zorder=3,
            )
            processed_axis.legend(loc="upper right")
        processed_axis.set_title(f"{channel} - Processed")
        processed_axis.set_ylabel("Processed")
        processed_axis.grid(alpha=0.2)

    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    return fig


def save_top_channel_plot(dataset: PulseDataset, summary: pd.DataFrame, output_dir: str | Path, top_k: int = 4) -> Path:
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    figure_path = target_dir / "top_channels.png"
    fig = build_top_channel_figure(dataset, summary, top_k=top_k)
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)
    return figure_path


def write_markdown_report(dataset: PulseDataset, summary: pd.DataFrame, output_dir: str | Path) -> Path:
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    report_path = target_dir / "analysis_report.md"
    csv_path = target_dir / "channel_summary.csv"
    summary.to_csv(csv_path, index=False)

    top_row = summary.iloc[0]
    lines = [
        "# PulseAgent Analysis Report",
        "",
        "## Dataset Overview",
        f"- Sheet: {dataset.sheet_name}",
        f"- Duration: {dataset.duration_seconds:.2f} s",
        f"- Sampling rate: {dataset.sampling_rate_hz:.2f} Hz",
        f"- Channels: {dataset.channels.shape[1]}",
        f"- Samples: {len(dataset.time)}",
        "",
        "## Best Channel",
        f"- Channel: {top_row['channel']}",
        f"- Quality score: {top_row['quality_score']:.2f}",
        f"- Estimated heart rate: {top_row['heart_rate_bpm']:.2f} bpm",
        f"- Dominant frequency: {top_row['dominant_frequency_hz']:.3f} Hz",
        "",
        "## Top 5 Channels",
        "",
        summary.head(5).to_markdown(index=False),
        "",
        "## Interpretation",
        "This MVP ranks channels by waveform stability, dominant pulse frequency, signal amplitude, and missing-data ratio.",
        "The next AI-agent layer can route user requests to quality assessment, feature extraction, channel comparison, and report-generation tools.",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
