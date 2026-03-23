from __future__ import annotations

import argparse

from pulse_agent.agent import answer_query
from pulse_agent.data_loader import load_pulse_workbook
from pulse_agent.signal_tools import summarize_channels


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PulseAgent natural-language analysis entrypoint")
    parser.add_argument("--input", default="Pulse Wave.xlsx", help="Path to the workbook")
    parser.add_argument(
        "--query",
        required=True,
        help="Natural-language request such as '比较 Ch3 和 Ch18' or '哪些通道最好？'",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset = load_pulse_workbook(args.input)
    summary = summarize_channels(dataset.channels, dataset.sampling_rate_hz)
    answer = answer_query(args.query, dataset, summary)
    print(answer)


if __name__ == "__main__":
    main()
