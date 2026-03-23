from __future__ import annotations

import argparse
from pathlib import Path

from pulse_agent.data_loader import load_pulse_workbook
from pulse_agent.reporting import save_top_channel_plot, write_markdown_report
from pulse_agent.signal_tools import summarize_channels


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PulseAgent MVP analysis pipeline")
    parser.add_argument("--input", default="Pulse Wave.xlsx", help="Path to the workbook")
    parser.add_argument("--output-dir", default="outputs", help="Directory for reports and plots")
    parser.add_argument("--top-k", type=int, default=4, help="Number of channels to visualize")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset = load_pulse_workbook(args.input)
    summary = summarize_channels(dataset.channels, dataset.sampling_rate_hz)

    output_dir = Path(args.output_dir)
    plot_path = save_top_channel_plot(dataset, summary, output_dir, top_k=args.top_k)
    report_path = write_markdown_report(dataset, summary, output_dir)

    print("PulseAgent analysis complete.")
    print(f"Report: {report_path}")
    print(f"Plot: {plot_path}")
    print("Top 5 channels:")
    print(summary.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
