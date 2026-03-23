from __future__ import annotations

import asyncio
import os
import re
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd
from llama_index.core.agent.workflow import ReActAgent, ToolCallResult
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.tools import FunctionTool
from llama_index.core.tools.types import ToolOutput
from llama_index.llms.openai_like import OpenAILike

from pulse_agent.data_loader import PulseDataset
from pulse_agent.indexing import build_summary_index, retrieve_summary_context
from pulse_agent.signal_tools import analyze_channel_similarity, run_experiment_search


@dataclass
class AgentDecision:
    intent: str
    channels: list[str]
    rationale: str
    agent_backend: str = "llamaindex"


@dataclass
class ExecutionStep:
    tool_name: str
    purpose: str
    inputs: dict[str, object]
    output: str
    duration_seconds: float | None = None


@dataclass
class LLMCallMetadata:
    request_id: str | None = None
    model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass
class AgentRun:
    query: str
    effective_query: str
    resolution_basis: dict[str, object] | None
    decision: AgentDecision
    steps: list[ExecutionStep]
    final_answer: str
    llm_metadata: LLMCallMetadata | None = None
    total_latency_seconds: float = 0.0
    first_tool_name: str | None = None
    turn_index: int = 1
    structured_result: dict[str, object] | None = None


@dataclass
class LLMConfig:
    api_key: str
    base_url: str
    model: str


@dataclass
class PulseContextMemory:
    turn_count: int = 0
    last_user_query: str | None = None
    last_effective_query: str | None = None
    last_intent: str | None = None
    selected_channels: list[str] | None = None
    recommended_channel: str | None = None

    def snapshot(self) -> dict[str, object]:
        return {
            "turn_count": self.turn_count,
            "last_user_query": self.last_user_query,
            "last_effective_query": self.last_effective_query,
            "last_intent": self.last_intent,
            "selected_channels": list(self.selected_channels or []),
            "recommended_channel": self.recommended_channel,
        }


def load_file_env() -> dict[str, str]:
    root = Path(__file__).resolve().parent.parent
    env_path = root / ".env"
    if not env_path.exists():
        return {}

    values: dict[str, str] = {}
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def get_llm_config() -> LLMConfig | None:
    file_env = load_file_env()
    api_key = (
        os.getenv("DASHSCOPE_API_KEY")
        or os.getenv("PULSE_AGENT_API_KEY")
        or file_env.get("DASHSCOPE_API_KEY")
        or file_env.get("PULSE_AGENT_API_KEY")
    )
    invalid_placeholders = {
        "",
        "your_dashscope_api_key_here",
        "your_key_here",
    }
    if api_key is None or api_key.strip() in invalid_placeholders:
        return None

    base_url = (
        os.getenv("PULSE_AGENT_BASE_URL")
        or file_env.get("PULSE_AGENT_BASE_URL")
        or "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    model = os.getenv("PULSE_AGENT_MODEL") or file_env.get("PULSE_AGENT_MODEL") or "qwen-plus"
    return LLMConfig(api_key=api_key, base_url=base_url, model=model)


def build_llm(config: LLMConfig) -> OpenAILike:
    return OpenAILike(
        model=config.model,
        api_key=config.api_key,
        api_base=config.base_url,
        temperature=0,
        is_chat_model=True,
        is_function_calling_model=True,
        context_window=128000,
    )


def _format_channel_row(row: pd.Series) -> str:
    return (
        f"{row['channel']}：质量分 {row['quality_score']:.2f}，"
        f"心率 {row['heart_rate_bpm']:.2f} bpm，"
        f"主频 {row['dominant_frequency_hz']:.3f} Hz，"
        f"幅值范围 {row['amplitude_range']:.3f}"
    )


def _infer_intent(query: str) -> str:
    lowered = query.lower()
    if any(token in lowered for token in ["experiment", "search", "参数", "实验", "调参", "配置"]):
        return "experiment_search"
    if any(token in lowered for token in ["retrieve", "retrieval", "index", "索引", "检索", "查找"]):
        return "index_retrieval"
    if any(token in lowered for token in ["similar", "similarity", "相似", "相关"]):
        return "channel_similarity"
    if any(token in lowered for token in ["compare", "比较", "对比", "前两个"]):
        return "compare_channels"
    if "ch" in lowered:
        return "channel_detail"
    if any(token in lowered for token in ["top", "best", "排行", "排名", "最值得关注"]):
        return "top_channels"
    return "overview"


def _extract_channels_from_query(query: str, available_channels: list[str]) -> list[str]:
    lowered_map = {channel.lower(): channel for channel in available_channels}
    found: list[str] = []
    for match in re.findall(r"\bch\s*(\d+)\b", query, flags=re.IGNORECASE):
        candidate = lowered_map.get(f"ch{int(match)}")
        if candidate and candidate not in found:
            found.append(candidate)
    return found


def _normalize_answer_text(text: str) -> str:
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
    normalized: list[str] = []
    previous_blank = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if previous_blank:
                continue
            normalized.append("")
            previous_blank = True
            continue
        normalized.append(stripped)
        previous_blank = False
    return "\n".join(normalized).strip()


def build_tools(dataset: PulseDataset, summary: pd.DataFrame, llm: OpenAILike) -> list[FunctionTool]:
    summary_index = build_summary_index(summary, llm=llm)

    def dataset_overview() -> str:
        top_rows = summary.head(3)
        lines = [
            "数据概览：",
            f"- 时长：{dataset.duration_seconds:.2f} 秒",
            f"- 采样率：{dataset.sampling_rate_hz:.2f} Hz",
            f"- 通道数：{dataset.channels.shape[1]}",
            f"- 采样点数：{len(dataset.time)}",
            "",
            "前 3 个最值得关注的通道：",
        ]
        lines.extend(f"- {_format_channel_row(row)}" for _, row in top_rows.iterrows())
        return "\n".join(lines)

    def top_channels(top_k: int = 5) -> str:
        clipped = max(1, min(int(top_k), len(summary)))
        lines = [f"前 {clipped} 个值得关注的通道："]
        lines.extend(f"- {_format_channel_row(row)}" for _, row in summary.head(clipped).iterrows())
        return "\n".join(lines)

    def channel_detail(channel: str) -> str:
        if channel not in summary["channel"].values:
            return f"未找到通道 {channel}。"
        row = summary.loc[summary["channel"] == channel].iloc[0]
        rank = int(summary.index[summary["channel"] == channel][0]) + 1
        lines = [
            f"{channel} 详情：",
            f"- 排名：{rank}/{len(summary)}",
            f"- 质量分：{row['quality_score']:.2f}",
            f"- 心率估计：{row['heart_rate_bpm']:.2f} bpm",
            f"- 主频：{row['dominant_frequency_hz']:.3f} Hz",
            f"- 峰值数量：{int(row['peak_count'])}",
            f"- 峰间距标准差：{row['peak_interval_std']:.4f} 秒",
            f"- 缺失比例：{row['missing_ratio']:.4f}",
        ]
        return "\n".join(lines)

    def compare_channels(left_channel: str, right_channel: str) -> str:
        if left_channel not in summary["channel"].values or right_channel not in summary["channel"].values:
            return "输入的通道名无效，请使用类似 Ch3、Ch18 这样的列名。"

        left = summary.loc[summary["channel"] == left_channel].iloc[0]
        right = summary.loc[summary["channel"] == right_channel].iloc[0]
        better = left if left["quality_score"] >= right["quality_score"] else right
        lines = [
            f"更推荐继续分析 {better['channel']}。",
            "依据如下：",
            f"- {left_channel}：质量分 {left['quality_score']:.2f}，心率 {left['heart_rate_bpm']:.2f} bpm，幅值范围 {left['amplitude_range']:.3f}",
            f"- {right_channel}：质量分 {right['quality_score']:.2f}，心率 {right['heart_rate_bpm']:.2f} bpm，幅值范围 {right['amplitude_range']:.3f}",
            f"- 综合质量分和波形动态范围，{better['channel']} 更适合后续继续分析。",
        ]
        return "\n".join(lines)

    def channel_similarity(channels: list[str]) -> str:
        valid = [channel for channel in channels if channel in dataset.channels.columns]
        if len(valid) < 2:
            return "至少需要 2 个有效通道才能做相似性分析。"

        similarity = analyze_channel_similarity(dataset.channels, dataset.sampling_rate_hz, valid)
        ranked = summary.loc[summary["channel"].isin(valid)].sort_values("quality_score", ascending=False)
        recommended = str(ranked.iloc[0]["channel"]) if not ranked.empty else valid[0]
        lines = [f"相似性分析通道：{', '.join(valid)}"]
        for _, row in similarity.iterrows():
            lines.append(
                f"- {row['left_channel']} vs {row['right_channel']}：Pearson 相似度 {row['pearson_similarity']:.4f}"
            )
        lines.append(f"- 如果只继续分析 1 个通道，推荐 {recommended}。")
        return "\n".join(lines)

    def experiment_search(top_k: int = 3) -> str:
        clipped = max(1, int(top_k))
        experiments = run_experiment_search(dataset.channels, dataset.sampling_rate_hz)
        lines = ["参数实验搜索结果："]
        for _, row in experiments.head(clipped).iterrows():
            lines.append(
                f"- {row['experiment_id']}：目标分 {row['objective_score']:.2f}，最佳通道 {row['best_channel']}，最佳质量分 {row['best_quality_score']:.2f}"
            )
        best = experiments.iloc[0]
        lines.extend(
            [
                "",
                "推荐配置：",
                f"- low_cut_hz：{best['low_cut_hz']:.1f}",
                f"- high_cut_hz：{best['high_cut_hz']:.1f}",
                f"- peak_min_distance_seconds：{best['peak_min_distance_seconds']:.2f}",
                f"- peak_height_scale：{best['peak_height_scale']:.2f}",
            ]
        )
        return "\n".join(lines)

    def indexed_channel_search(query: str, top_k: int = 3) -> str:
        contexts = retrieve_summary_context(summary_index, query=query, top_k=top_k)
        quality_query = any(token in query for token in ["高质量", "优质", "质量最高", "最值得关注"])

        if quality_query:
            lines = [f"索引检索结果：{query}", "索引触发后按全体通道质量分重排："]
            for _, row in summary.head(max(1, int(top_k))).iterrows():
                lines.append(
                    f"- {row['channel']}：质量分 {row['quality_score']:.2f}，"
                    f"心率 {row['heart_rate_bpm']:.2f} bpm，"
                    f"主频 {row['dominant_frequency_hz']:.3f} Hz"
                )
            return "\n".join(lines)

        if not contexts:
            return "索引中没有检索到相关通道，请换一个更具体的查询。"

        lines = [f"索引检索结果：{query}"]
        for item in contexts:
            row = summary.loc[summary["channel"] == item["channel"]].iloc[0]
            lines.append(
                f"- {item['channel']}：质量分 {row['quality_score']:.2f}，"
                f"心率 {row['heart_rate_bpm']:.2f} bpm，"
                f"主频 {row['dominant_frequency_hz']:.3f} Hz"
            )
        return "\n".join(lines)

    return [
        FunctionTool.from_defaults(fn=dataset_overview, name="dataset_overview", description="概览当前脉搏波数据集。"),
        FunctionTool.from_defaults(fn=top_channels, name="top_channels", description="返回最值得关注的通道排行。"),
        FunctionTool.from_defaults(fn=channel_detail, name="channel_detail", description="查看单个通道的详细指标。"),
        FunctionTool.from_defaults(fn=compare_channels, name="compare_channels", description="对比两个通道。"),
        FunctionTool.from_defaults(fn=channel_similarity, name="channel_similarity", description="分析多个通道的相似性。"),
        FunctionTool.from_defaults(fn=experiment_search, name="experiment_search", description="比较多组信号处理参数并给出推荐配置。"),
        FunctionTool.from_defaults(
            fn=indexed_channel_search,
            name="indexed_channel_search",
            description="基于 LlamaIndex 的通道摘要索引做检索，适合处理查找、索引、检索类问题。",
        ),
    ]


def build_system_prompt() -> str:
    return (
        "你是 PulseAgent，一个面向脉搏波数据分析的 AI Agent。\n"
        "你的任务是根据用户问题选择合适的工具，而不是自己编造分析结果。\n"
        "回答要求：\n"
        "1. 使用中文，简洁作答。\n"
        "2. 不要输出空话和客套话。\n"
        "3. 不要插入多余空行。\n"
        "4. 如果单个工具已经给出充分结果，优先直接基于该工具结果回答。\n"
        "5. 用户可能提出跟进问题，例如“那比较前两个”“再对更好的那个做一次参数实验”，需要结合上下文理解。\n"
    )


def build_agent_runner(dataset: PulseDataset, summary: pd.DataFrame, llm_config: LLMConfig) -> ReActAgent:
    llm = build_llm(llm_config)
    tools = build_tools(dataset, summary, llm=llm)
    return ReActAgent(
        name="PulseAgent",
        description="用于脉搏波数据分析的工具调用代理",
        tools=tools,
        llm=llm,
        system_prompt=build_system_prompt(),
        streaming=False,
        verbose=False,
        allow_parallel_tool_calls=False,
    )


def _tool_output_to_step(tool_output: ToolOutput, duration_seconds: float | None = None) -> ExecutionStep:
    raw_input = tool_output.raw_input if isinstance(tool_output.raw_input, dict) else {}
    clean_inputs = raw_input["kwargs"] if "kwargs" in raw_input and isinstance(raw_input["kwargs"], dict) else raw_input
    return ExecutionStep(
        tool_name=tool_output.tool_name,
        purpose="LlamaIndex 选择并调用该工具完成当前子任务。",
        inputs=clean_inputs,
        output=str(tool_output.content),
        duration_seconds=duration_seconds,
    )


def _step_from_tool_result(event: ToolCallResult, duration_seconds: float | None = None) -> ExecutionStep:
    return ExecutionStep(
        tool_name=event.tool_name,
        purpose="LlamaIndex 选择并调用该工具完成当前子任务。",
        inputs=event.tool_kwargs or {},
        output=str(event.tool_output.content),
        duration_seconds=duration_seconds,
    )


def _infer_recommended_channel(steps: list[ExecutionStep], summary: pd.DataFrame) -> str | None:
    for step in reversed(steps):
        if step.tool_name == "compare_channels":
            left = str(step.inputs.get("left_channel", ""))
            right = str(step.inputs.get("right_channel", ""))
            if left in summary["channel"].values and right in summary["channel"].values:
                left_score = float(summary.loc[summary["channel"] == left, "quality_score"].iloc[0])
                right_score = float(summary.loc[summary["channel"] == right, "quality_score"].iloc[0])
                return left if left_score >= right_score else right
        if step.tool_name == "channel_detail":
            channel = str(step.inputs.get("channel", ""))
            if channel:
                return channel
        if step.tool_name == "channel_similarity":
            channels = step.inputs.get("channels", [])
            if isinstance(channels, list):
                ranked = summary.loc[summary["channel"].isin(channels)].sort_values("quality_score", ascending=False)
                if not ranked.empty:
                    return str(ranked.iloc[0]["channel"])
    return str(summary.iloc[0]["channel"]) if not summary.empty else None


def _build_structured_result(
    query: str,
    effective_query: str,
    decision: AgentDecision,
    steps: list[ExecutionStep],
    dataset: PulseDataset,
    summary: pd.DataFrame,
    total_latency_seconds: float,
    first_tool_name: str | None,
    memory_snapshot: dict[str, object] | None = None,
    resolution_basis: dict[str, object] | None = None,
) -> dict[str, object]:
    tool_sequence = [step.tool_name for step in steps]
    effective_intent = decision.intent
    if "experiment_search" in tool_sequence:
        effective_intent = "experiment_search"
    elif "indexed_channel_search" in tool_sequence:
        effective_intent = "index_retrieval"
    elif "channel_similarity" in tool_sequence:
        effective_intent = "channel_similarity"
    elif "compare_channels" in tool_sequence:
        effective_intent = "compare_channels"
    elif "channel_detail" in tool_sequence:
        effective_intent = "channel_detail"
    elif "top_channels" in tool_sequence:
        effective_intent = "top_channels"
    elif "dataset_overview" in tool_sequence:
        effective_intent = "overview"

    selected_channels = list(decision.channels)
    for step in steps:
        if step.tool_name == "indexed_channel_search":
            matched_channels = re.findall(r"\bCh\d+\b", step.output, flags=re.IGNORECASE)
            if matched_channels:
                selected_channels = list(dict.fromkeys(matched_channels))
                break
        if step.tool_name == "compare_channels":
            selected_channels = [
                str(step.inputs.get("left_channel", "")),
                str(step.inputs.get("right_channel", "")),
            ]
            selected_channels = [channel for channel in selected_channels if channel]
            break
        if step.tool_name == "channel_detail":
            channel = str(step.inputs.get("channel", ""))
            if channel:
                selected_channels = [channel]
                break
        if step.tool_name == "channel_similarity":
            channels = step.inputs.get("channels", [])
            if isinstance(channels, list):
                selected_channels = [str(channel) for channel in channels]
                break

    recommended_channel = _infer_recommended_channel(steps, summary)
    chart_hint = {
        "overview": "top_channel_waveform",
        "top_channels": "top_channel_waveform",
        "channel_detail": "single_channel_waveform",
        "compare_channels": "channel_comparison",
        "channel_similarity": "channel_overlay",
        "experiment_search": "before_after_processing",
        "index_retrieval": "top_channel_waveform",
    }.get(effective_intent, "top_channel_waveform")

    result: dict[str, object] = {
        "query": query,
        "effective_query": effective_query,
        "intent": effective_intent,
        "agent_backend": decision.agent_backend,
        "selected_channels": selected_channels,
        "recommended_channel": recommended_channel,
        "tool_sequence": tool_sequence,
        "first_tool_name": first_tool_name,
        "tool_count": len(steps),
        "chart_hint": chart_hint,
        "latency_seconds": round(total_latency_seconds, 3),
    }

    if "experiment_search" in tool_sequence:
        experiments = run_experiment_search(dataset.channels, dataset.sampling_rate_hz)
        best = experiments.iloc[0]
        result["recommended_config"] = {
            "low_cut_hz": float(best["low_cut_hz"]),
            "high_cut_hz": float(best["high_cut_hz"]),
            "peak_min_distance_seconds": float(best["peak_min_distance_seconds"]),
            "peak_height_scale": float(best["peak_height_scale"]),
        }

    if memory_snapshot is not None:
        result["memory_snapshot"] = memory_snapshot
    if resolution_basis is not None:
        result["resolution_basis"] = resolution_basis

    return result


class PulseAgentSession:
    def __init__(self, dataset: PulseDataset, summary: pd.DataFrame, llm_config: LLMConfig | None = None) -> None:
        self.dataset = dataset
        self.summary = summary
        self.llm_config = llm_config or get_llm_config()
        if self.llm_config is None:
            raise RuntimeError("未检测到可用的 LLM API 配置，无法运行 LlamaIndex Agent。")

        self.runner = build_agent_runner(dataset, summary, self.llm_config)
        self.chat_memory = ChatMemoryBuffer.from_defaults(llm=build_llm(self.llm_config))
        self.context_memory = PulseContextMemory(selected_channels=[])
        self.turn_index = 0
        self.run_history: list[AgentRun] = []

    def _extract_channels_from_text(self, text: str) -> list[str]:
        found: list[str] = []
        for match in re.findall(r"\bCh\s*(\d+)\b", text, flags=re.IGNORECASE):
            candidate = f"Ch{int(match)}"
            if candidate in self.summary["channel"].values and candidate not in found:
                found.append(candidate)
        return found

    def _extract_recommended_channel(self, text: str) -> str | None:
        patterns = [
            r"推荐(?:继续分析)?\s*(Ch\d+)",
            r"(Ch\d+)\s*更优",
            r"(Ch\d+)\s*更值得",
            r"优先分析\s*(Ch\d+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                return f"Ch{int(re.sub(r'[^0-9]', '', match.group(1)))}"
        return None

    def _get_last_selected_channels(self) -> list[str]:
        if not self.run_history:
            return []
        last_run = self.run_history[-1]
        structured = last_run.structured_result or {}
        memory_snapshot = structured.get("memory_snapshot", {}) if isinstance(structured, dict) else {}

        for candidate in [
            memory_snapshot.get("selected_channels"),
            structured.get("selected_channels"),
        ]:
            if isinstance(candidate, list):
                channels = [str(item) for item in candidate if str(item)]
                if channels:
                    return channels
        return []

    def _get_last_recommended_channel(self) -> str | None:
        if not self.run_history:
            return None
        last_run = self.run_history[-1]
        structured = last_run.structured_result or {}
        memory_snapshot = structured.get("memory_snapshot", {}) if isinstance(structured, dict) else {}

        for candidate in [
            memory_snapshot.get("recommended_channel"),
            structured.get("recommended_channel"),
        ]:
            if candidate:
                return str(candidate)
        return self._extract_recommended_channel(last_run.final_answer)

    def _contextualize_query(self, query: str) -> tuple[str, dict[str, object]]:
        explicit_channels = self._extract_channels_from_text(query)
        if explicit_channels or not self.run_history:
            return query, {"mode": "direct", "explicit_channels": explicit_channels}

        last_run = self.run_history[-1]
        last_selected_channels = self._get_last_selected_channels()
        if "前两个" in query and len(last_selected_channels) >= 2:
            source_prefix = ""
            last_intent = (last_run.structured_result or {}).get("intent")
            if last_intent == "index_retrieval" or "检索结果" in query:
                source_prefix = "基于上一轮检索结果，"
            resolved_query = (
                f"{source_prefix}比较 {last_selected_channels[0]} 和 {last_selected_channels[1]}，"
                "并解释更推荐继续分析哪个通道"
            )
            return resolved_query, {
                "mode": "resolved_from_previous_selected_channels",
                "source_intent": last_intent,
                "source_channels": last_selected_channels[:2],
                "source_turn_index": last_run.turn_index,
            }

        recommended_channel = self._get_last_recommended_channel()
        if recommended_channel:
            query = query.replace("更好的那个", recommended_channel)
            query = query.replace("更优的那个", recommended_channel)
            query = query.replace("推荐的那个", recommended_channel)
            query = query.replace("那个通道", recommended_channel)
            return query, {
                "mode": "resolved_from_recommended_channel",
                "recommended_channel": recommended_channel,
                "source_turn_index": last_run.turn_index,
            }
        return query, {"mode": "direct_after_memory_check"}

    def _build_memory_context_message(self) -> ChatMessage | None:
        snapshot = self.context_memory.snapshot()
        if snapshot["turn_count"] == 0:
            return None

        selected_channels = snapshot["selected_channels"] or []
        memory_lines = [
            "会话记忆摘要：",
            f"- 已完成轮次：{snapshot['turn_count']}",
        ]
        if snapshot["last_intent"]:
            memory_lines.append(f"- 上一轮任务意图：{snapshot['last_intent']}")
        if selected_channels:
            memory_lines.append(f"- 最近关注通道：{', '.join(selected_channels)}")
        if snapshot["recommended_channel"]:
            memory_lines.append(f"- 当前推荐通道：{snapshot['recommended_channel']}")
        if snapshot["last_effective_query"]:
            memory_lines.append(f"- 上一轮实际执行问题：{snapshot['last_effective_query']}")

        return ChatMessage(role=MessageRole.SYSTEM, content="\n".join(memory_lines))

    def _update_context_memory(self, query: str, effective_query: str, structured_result: dict[str, object]) -> None:
        self.context_memory.turn_count = self.turn_index
        self.context_memory.last_user_query = query
        self.context_memory.last_effective_query = effective_query
        self.context_memory.last_intent = str(structured_result.get("intent")) if structured_result.get("intent") else None

        selected_channels = structured_result.get("selected_channels", [])
        if isinstance(selected_channels, list):
            self.context_memory.selected_channels = [str(item) for item in selected_channels]
        else:
            self.context_memory.selected_channels = []

        recommended_channel = structured_result.get("recommended_channel")
        self.context_memory.recommended_channel = str(recommended_channel) if recommended_channel else None

    def run(self, query: str) -> AgentRun:
        effective_query, resolution_basis = self._contextualize_query(query)
        total_start = perf_counter()
        trace_steps, raw_answer = asyncio.run(self._run_workflow_once(effective_query))
        total_latency = perf_counter() - total_start
        self.turn_index += 1

        decision = AgentDecision(
            intent=_infer_intent(effective_query),
            channels=_extract_channels_from_query(effective_query, self.summary["channel"].tolist()),
            rationale="由 LlamaIndex function-calling agent 根据当前问题和会话上下文自动选择工具链。",
            agent_backend="llamaindex",
        )

        if len(trace_steps) == 1:
            raw_answer = trace_steps[0].output
        final_answer = _normalize_answer_text(raw_answer)

        structured_result = _build_structured_result(
            query=query,
            effective_query=effective_query,
            decision=decision,
            steps=trace_steps,
            dataset=self.dataset,
            summary=self.summary,
            total_latency_seconds=total_latency,
            first_tool_name=trace_steps[0].tool_name if trace_steps else None,
            memory_snapshot=self.context_memory.snapshot(),
            resolution_basis=resolution_basis,
        )
        self._update_context_memory(query, effective_query, structured_result)
        structured_result["memory_snapshot"] = self.context_memory.snapshot()

        run = AgentRun(
            query=query,
            effective_query=effective_query,
            resolution_basis=resolution_basis,
            decision=decision,
            steps=trace_steps,
            final_answer=final_answer,
            llm_metadata=LLMCallMetadata(model=self.llm_config.model),
            total_latency_seconds=total_latency,
            first_tool_name=trace_steps[0].tool_name if trace_steps else None,
            turn_index=self.turn_index,
            structured_result=structured_result,
        )
        self.run_history.append(run)
        return run

    async def _run_workflow_once(self, query: str) -> tuple[list[ExecutionStep], str]:
        chat_history = self.chat_memory.get_all()
        memory_context_message = self._build_memory_context_message()
        if memory_context_message is not None:
            chat_history = [*chat_history, memory_context_message]

        handler = self.runner.run(user_msg=query, memory=self.chat_memory, chat_history=chat_history)
        trace_steps: list[ExecutionStep] = []
        seen_signatures: set[tuple[str, str, str]] = set()
        last_step_started = perf_counter()

        async for event in handler.stream_events():
            if isinstance(event, ToolCallResult):
                step_latency = perf_counter() - last_step_started
                trace_step = _step_from_tool_result(event, duration_seconds=step_latency)
                signature = (trace_step.tool_name, str(trace_step.inputs), trace_step.output)
                if signature not in seen_signatures:
                    seen_signatures.add(signature)
                    trace_steps.append(trace_step)
                last_step_started = perf_counter()

        result = await handler
        response_text = ""
        if hasattr(result, "response") and getattr(result.response, "content", None):
            response_text = str(result.response.content)
        else:
            response_text = str(result)
        return trace_steps, response_text


def run_agent(query: str, dataset: PulseDataset, summary: pd.DataFrame) -> AgentRun:
    return PulseAgentSession(dataset, summary).run(query)


def format_agent_run(run: AgentRun) -> str:
    lines = [
        "PulseAgent 输出",
        f"- 轮次：{run.turn_index}",
        f"- 用户问题：{run.query}",
        f"- 解析后问题：{run.effective_query}",
        f"- 解析依据：{run.resolution_basis}",
        f"- 意图：{run.decision.intent}",
        f"- 运行后端：{run.decision.agent_backend}",
        f"- 说明：{run.decision.rationale}",
        f"- 总耗时：{run.total_latency_seconds:.2f}s",
        f"- 首工具：{run.first_tool_name or 'N/A'}",
    ]
    if run.llm_metadata and run.llm_metadata.model:
        lines.append(f"- 模型：{run.llm_metadata.model}")

    lines.extend(["", "执行轨迹："])
    for index, step in enumerate(run.steps, start=1):
        lines.append(f"{index}. 工具：{step.tool_name}")
        lines.append(f"   输入：{step.inputs}")
        if step.duration_seconds is not None:
            lines.append(f"   耗时：{step.duration_seconds:.2f}s")

    lines.extend(["", "最终回答：", run.final_answer])
    if run.structured_result is not None:
        lines.extend(["", "结构化结果：", str(run.structured_result)])
    return "\n".join(lines)


def answer_query(query: str, dataset: PulseDataset, summary: pd.DataFrame) -> str:
    return format_agent_run(run_agent(query, dataset, summary))
