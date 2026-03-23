from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from pulse_agent.agent import run_agent
from pulse_agent.data_loader import load_pulse_workbook
from pulse_agent.signal_tools import summarize_channels


@dataclass
class EvalCase:
    id: str
    category: str
    query: str
    expected_tools: list[str]
    expected_first_tool: str | None = None


@dataclass
class EvalResult:
    id: str
    category: str
    query: str
    expected_tools: list[str]
    expected_first_tool: str | None
    actual_tools: list[str]
    actual_first_tool: str | None
    contains_expected_tools: bool
    first_tool_match: bool
    tool_count: int
    latency_seconds: float
    first_tool_from_run: str | None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate PulseAgent tool selection on a fixed case set.")
    parser.add_argument("--input", default="Pulse Wave.xlsx", help="Path to the workbook")
    parser.add_argument("--cases", default="eval_cases.json", help="Path to evaluation case JSON")
    parser.add_argument("--output", default="", help="Optional path to save detailed JSON results")
    return parser


def load_cases(path: str | Path) -> list[EvalCase]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalCase(**item) for item in payload]


def evaluate_case(case: EvalCase, dataset, summary) -> EvalResult:
    start = perf_counter()
    run = run_agent(case.query, dataset, summary)
    latency_seconds = perf_counter() - start

    actual_tools = [step.tool_name for step in run.steps]
    actual_first_tool = actual_tools[0] if actual_tools else None
    contains_expected_tools = all(tool in actual_tools for tool in case.expected_tools)
    first_tool_match = case.expected_first_tool == actual_first_tool

    return EvalResult(
        id=case.id,
        category=case.category,
        query=case.query,
        expected_tools=case.expected_tools,
        expected_first_tool=case.expected_first_tool,
        actual_tools=actual_tools,
        actual_first_tool=actual_first_tool,
        contains_expected_tools=contains_expected_tools,
        first_tool_match=first_tool_match,
        tool_count=len(actual_tools),
        latency_seconds=latency_seconds,
        first_tool_from_run=run.first_tool_name,
    )


def print_summary(results: list[EvalResult]) -> None:
    total = len(results)
    tool_hit = sum(result.contains_expected_tools for result in results)
    first_hit = sum(result.first_tool_match for result in results)
    avg_latency = sum(result.latency_seconds for result in results) / total if total else 0.0

    print("PulseAgent Evaluation Summary")
    print(f"- Total cases: {total}")
    print(f"- Expected-tool hit rate: {tool_hit}/{total} = {tool_hit / total:.2%}" if total else "- Expected-tool hit rate: N/A")
    print(f"- First-tool hit rate: {first_hit}/{total} = {first_hit / total:.2%}" if total else "- First-tool hit rate: N/A")
    print(f"- Average latency: {avg_latency:.2f}s")
    print("")
    print("Per-case results:")
    for result in results:
        status = "PASS" if result.contains_expected_tools else "FAIL"
        first_status = "PASS" if result.first_tool_match else "FAIL"
        print(
            f"[{status}/{first_status}] {result.id} | "
            f"expected={result.expected_tools} | actual={result.actual_tools} | "
            f"first={result.first_tool_from_run} | latency={result.latency_seconds:.2f}s"
        )


def main() -> None:
    args = build_parser().parse_args()
    dataset = load_pulse_workbook(args.input)
    summary = summarize_channels(dataset.channels, dataset.sampling_rate_hz)
    cases = load_cases(args.cases)
    results = [evaluate_case(case, dataset, summary) for case in cases]

    print_summary(results)

    if args.output:
        payload = [asdict(result) for result in results]
        Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print("")
        print(f"Detailed results saved to: {args.output}")


if __name__ == "__main__":
    main()
