from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pulse_agent.agent import PulseAgentSession, get_llm_config
from pulse_agent.data_loader import load_pulse_workbook
from pulse_agent.reporting import (
    build_channel_overlay_figure,
    build_selected_channel_figure,
    build_top_channel_figure,
    build_windowed_comparison_figure,
)
from pulse_agent.signal_tools import AnalysisConfig, get_best_experiment_config, summarize_channels


st.set_page_config(page_title="PulseAgent", layout="wide")

DEMO_FLOWS = {
    "上下文跟问演示": [
        "先概览这份数据，再给我前 3 个最值得关注的通道",
        "那比较前两个",
        "再对更好的那个做一次参数实验",
    ],
    "指定通道分析": [
        "比较 Ch3 和 Ch18，并解释更推荐继续分析哪个通道",
        "那把更好的那个单独展开讲一下",
    ],
    "相似性筛选演示": [
        "比较 Ch23、Ch24、Ch18 的相似性，并推荐一个最值得继续分析的通道",
        "那比较前两个",
        "再对推荐的那个做一次参数实验",
    ],
    "索引检索演示": [
        "用索引检索和高质量通道相关的内容",
        "再比较检索结果里前两个通道",
    ],
}


def load_dataset_from_upload(uploaded_file) -> tuple[object, pd.DataFrame]:
    suffix = Path(uploaded_file.name).suffix or ".xlsx"
    with TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir) / f"uploaded{suffix}"
        temp_path.write_bytes(uploaded_file.getvalue())
        dataset = load_pulse_workbook(temp_path)
    summary = summarize_channels(dataset.channels, dataset.sampling_rate_hz)
    return dataset, summary


def render_metric_card(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div style="
            border: 1px solid rgba(15, 23, 42, 0.08);
            border-radius: 16px;
            padding: 14px 16px;
            background: linear-gradient(180deg, rgba(255,255,255,0.98), rgba(248,250,252,0.94));
            min-height: 92px;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.05);
        ">
            <div style="font-size: 0.88rem; color: #64748b; margin-bottom: 8px;">{label}</div>
            <div style="font-size: 1.15rem; font-weight: 700; color: #0f172a; line-height: 1.35;">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_answer_card(answer: str, turn_index: int) -> None:
    st.markdown(
        f"""
        <div style="
            border: 1px solid rgba(14, 116, 144, 0.12);
            border-radius: 20px;
            padding: 22px 24px;
            background: linear-gradient(135deg, rgba(224,242,254,0.96), rgba(255,255,255,0.98));
            box-shadow: 0 18px 40px rgba(14, 116, 144, 0.08);
            margin-bottom: 10px;
        ">
            <div style="font-size: 0.92rem; color: #0369a1; margin-bottom: 10px;">当前回答 · 第 {turn_index} 轮</div>
            <div style="font-size: 1.05rem; color: #0f172a; line-height: 1.8; white-space: pre-wrap;">{answer}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_context_resolution(run) -> None:
    st.subheader("上下文解析")
    st.write(
        {
            "用户原问题": run.query,
            "Agent 实际执行问题": run.effective_query,
            "解析依据": run.resolution_basis or {},
        }
    )
    if run.query != run.effective_query:
        st.caption("这说明当前轮使用了会话记忆，对省略式跟问做了补全。")
    else:
        st.caption("这一轮不依赖历史补全，直接按当前问题执行。")


def render_trace(run) -> None:
    st.subheader("执行轨迹")
    if not run.steps:
        st.info("本次回答没有记录到工具调用轨迹。")
        return

    for index, step in enumerate(run.steps, start=1):
        with st.expander(f"步骤 {index}: {step.tool_name}", expanded=index == 1):
            meta = {
                "目的": step.purpose,
                "耗时": f"{step.duration_seconds:.2f}s" if step.duration_seconds is not None else "N/A",
            }
            st.write(meta)
            if step.inputs:
                st.json(step.inputs)
            else:
                st.caption("无参数")
            st.text(step.output)


def render_structured_result(run) -> None:
    st.subheader("结构化结果")
    if not run.structured_result:
        st.caption("当前没有结构化结果。")
        return
    st.json(run.structured_result)


def render_history(history: list[dict[str, str]]) -> None:
    st.subheader("对话历史")
    if not history:
        st.caption("当前还没有历史轮次。")
        return
    for item in history:
        with st.expander(f"第 {item['turn_index']} 轮 · {item['query'][:40]}", expanded=False):
            st.write({"问题": item["query"]})
            st.text(item["answer"])


def infer_visual_intent(query: str, run) -> tuple[str, list[str]]:
    lowered = query.lower()
    channel_matches = re.findall(r"\bch\s*(\d+)\b", query, flags=re.IGNORECASE)
    query_channels = [f"Ch{int(match)}" for match in channel_matches]
    channels = query_channels or run.decision.channels

    if any(token in lowered for token in ["experiment", "search", "参数", "实验", "调参", "配置"]):
        return "experiment_search", channels
    if any(token in lowered for token in ["similar", "similarity", "相似", "相关"]) or len(channels) >= 3:
        return "channel_similarity", channels
    if len(channels) == 2 or any(token in lowered for token in ["compare", "比较", "对比", "前两个"]):
        return "compare_channels", channels
    if len(channels) == 1:
        return "channel_detail", channels
    return run.decision.intent, channels


def pick_chart(query: str, run, dataset, summary, top_k: int, window_start: float, window_duration: float):
    intent, channels = infer_visual_intent(query, run)
    overlay_config = AnalysisConfig()

    if intent == "experiment_search":
        best_config, _ = get_best_experiment_config(dataset.channels, dataset.sampling_rate_hz)
        figure = build_windowed_comparison_figure(
            dataset,
            summary,
            best_config,
            top_k=top_k,
            window_start_seconds=float(window_start),
            window_duration_seconds=float(window_duration),
        )
        return (
            "参数优化前后对比图",
            "上图为原始波形，下图为按推荐参数处理后的波形，红点表示检测到的峰值。",
            figure,
        )

    if intent == "compare_channels" and len(channels) >= 2:
        figure = build_selected_channel_figure(
            dataset,
            channels[:2],
            window_start_seconds=float(window_start),
            window_duration_seconds=float(window_duration),
        )
        return (
            "指定通道对比图",
            "将问题中提到的两个通道放在同一时间窗下展示，便于直接比较波形质量与稳定性。",
            figure,
        )

    if intent == "channel_similarity" and len(channels) >= 2:
        figure = build_channel_overlay_figure(
            dataset,
            channels,
            dataset.sampling_rate_hz,
            config=overlay_config,
            window_start_seconds=float(window_start),
            window_duration_seconds=float(window_duration),
        )
        return (
            "相似性归一化叠加图",
            "先做基础预处理，再归一化叠加展示，更容易观察波形同步性和形态相似度。",
            figure,
        )

    if intent == "channel_detail" and channels:
        figure = build_selected_channel_figure(
            dataset,
            channels[:1],
            window_start_seconds=float(window_start),
            window_duration_seconds=float(window_duration),
        )
        return (
            "指定通道波形图",
            "展示当前问题中点名通道在指定时间窗内的原始波形细节。",
            figure,
        )

    figure = build_top_channel_figure(dataset, summary, top_k=top_k)
    return (
        "优质通道原始波形图",
        "默认展示当前质量排名靠前的通道，适合作为整体入口视图。",
        figure,
    )


def get_dataset_signature(uploaded_file) -> str:
    return f"{uploaded_file.name}:{uploaded_file.size}"


def init_ui_state() -> None:
    st.session_state.setdefault("query_input", DEMO_FLOWS["上下文跟问演示"][0])
    st.session_state.setdefault("pending_query_input", None)


def get_context_snapshot() -> dict[str, object]:
    history = st.session_state.get("conversation_history", [])
    last_run = st.session_state.get("last_run")
    if last_run is None:
        return {
            "turn_count": len(history),
            "selected_channels": [],
            "recommended_channel": None,
            "last_intent": None,
            "last_effective_query": None,
        }
    structured = last_run.structured_result or {}
    memory_snapshot = structured.get("memory_snapshot", {}) if isinstance(structured, dict) else {}
    return {
        "turn_count": memory_snapshot.get("turn_count", len(history)),
        "selected_channels": memory_snapshot.get("selected_channels", structured.get("selected_channels", [])),
        "recommended_channel": memory_snapshot.get("recommended_channel", structured.get("recommended_channel")),
        "last_intent": memory_snapshot.get("last_intent", structured.get("intent")),
        "last_effective_query": memory_snapshot.get("last_effective_query"),
    }


def render_flow_guide(flow_name: str, steps: list[str]) -> None:
    history = st.session_state.get("conversation_history", [])
    next_index = min(len(history), len(steps) - 1)
    st.caption("建议不要把问题写死成独立单轮，而是按会话链路逐步追问。")
    for index, step in enumerate(steps, start=1):
        prefix = "当前推荐" if index - 1 == next_index else "参考步骤"
        st.markdown(f"**{prefix} {index}**")
        st.caption(step)

    action_cols = st.columns(2)
    with action_cols[0]:
        if st.button("填入首问", width="stretch"):
            st.session_state["pending_query_input"] = steps[0]
            st.rerun()
    with action_cols[1]:
        if st.button("填入下一问", width="stretch"):
            st.session_state["pending_query_input"] = steps[next_index]
            st.rerun()


def render_context_memory() -> None:
    snapshot = get_context_snapshot()
    st.markdown("**上下文记忆**")
    st.caption("来源：LlamaIndex chat memory + 项目级结构化 memory")
    st.caption(f"已记录轮次：{snapshot['turn_count']}")
    if snapshot["last_intent"]:
        st.caption(f"上一轮任务：{snapshot['last_intent']}")
    if snapshot["last_effective_query"]:
        st.caption(f"上一轮实际执行：{snapshot['last_effective_query']}")
    if snapshot["selected_channels"]:
        st.caption(f"最近通道：{', '.join(snapshot['selected_channels'])}")
    if snapshot["recommended_channel"]:
        st.caption(f"当前推荐通道：{snapshot['recommended_channel']}")
    if not snapshot["turn_count"]:
        st.caption("还没有会话记忆，先运行一轮问题。")


def build_run_markdown(run, chart_title: str, chart_caption: str) -> str:
    lines = [
        "# PulseAgent 分析导出",
        "",
        "## 当前问题",
        run.query,
        "",
        "## 最终回答",
        run.final_answer,
        "",
        "## 运行摘要",
        f"- 轮次：{run.turn_index}",
        f"- 意图：{run.decision.intent}",
        f"- 后端：{run.decision.agent_backend}",
        f"- 首工具：{run.first_tool_name or 'N/A'}",
        f"- 工具数：{len(run.steps)}",
        f"- 总耗时：{run.total_latency_seconds:.2f}s",
        "",
        "## 图表信息",
        f"- 图表标题：{chart_title}",
        f"- 图表说明：{chart_caption}",
        "",
        "## 执行轨迹",
    ]
    for index, step in enumerate(run.steps, start=1):
        lines.extend(
            [
                f"### 步骤 {index}: {step.tool_name}",
                f"- 目的：{step.purpose}",
                f"- 输入：`{json.dumps(step.inputs, ensure_ascii=False)}`",
                f"- 耗时：{step.duration_seconds:.2f}s" if step.duration_seconds is not None else "- 耗时：N/A",
                "",
                "```text",
                step.output,
                "```",
                "",
            ]
        )
    if run.structured_result:
        lines.extend(
            [
                "## 结构化结果",
                "```json",
                json.dumps(run.structured_result, ensure_ascii=False, indent=2),
                "```",
            ]
        )
    return "\n".join(lines).strip() + "\n"


def build_export_payload(run, chart_title: str, chart_caption: str) -> dict[str, object]:
    return {
        "query": run.query,
        "effective_query": run.effective_query,
        "final_answer": run.final_answer,
        "turn_index": run.turn_index,
        "intent": run.decision.intent,
        "agent_backend": run.decision.agent_backend,
        "first_tool_name": run.first_tool_name,
        "tool_count": len(run.steps),
        "total_latency_seconds": run.total_latency_seconds,
        "chart": {
            "title": chart_title,
            "caption": chart_caption,
        },
        "steps": [
            {
                "tool_name": step.tool_name,
                "purpose": step.purpose,
                "inputs": step.inputs,
                "output": step.output,
                "duration_seconds": step.duration_seconds,
            }
            for step in run.steps
        ],
        "structured_result": run.structured_result,
    }


def main() -> None:
    init_ui_state()
    pending_query = st.session_state.get("pending_query_input")
    if pending_query is not None:
        st.session_state["query_input"] = pending_query
        st.session_state["pending_query_input"] = None

    st.title("PulseAgent")
    st.caption("上传脉搏波工作簿，输入问题，让 Agent 在同一会话中连续分析，并返回结论、执行轨迹和证据图。")

    with st.sidebar:
        st.header("输入区")
        uploaded_file = st.file_uploader("上传工作簿", type=["xlsx"])
        flow_name = st.selectbox("演示链路", list(DEMO_FLOWS.keys()), index=0)
        render_flow_guide(flow_name, DEMO_FLOWS[flow_name])
        st.markdown("---")
        render_context_memory()
        st.markdown("---")
        query = st.text_area("当前问题", key="query_input", height=110)
        run_clicked = st.button("发送问题", type="primary", width="stretch")
        reset_clicked = st.button("重置会话", width="stretch")

        with st.expander("高级设置", expanded=False):
            top_k = st.slider("图中显示前几个通道", min_value=1, max_value=4, value=2)
            window_duration = st.slider("时间窗长度（秒）", min_value=3, max_value=20, value=8)
            window_start = st.slider("时间窗起点（秒）", min_value=0, max_value=52, value=10)

    llm_config = get_llm_config()
    if llm_config is None:
        st.error("当前未检测到可用的 LLM 配置。请先在项目根目录 `.env` 中配置 DashScope API。")
        return

    if not uploaded_file:
        st.info("请先上传一个 `.xlsx` 脉搏波工作簿。")
        return

    dataset_signature = get_dataset_signature(uploaded_file)

    if reset_clicked:
        for key in [
            "agent_session",
            "conversation_history",
            "last_run",
            "last_query",
            "dataset_signature",
            "dataset",
            "summary",
            "last_run_error",
        ]:
            st.session_state.pop(key, None)
        st.session_state["query_input"] = DEMO_FLOWS["上下文跟问演示"][0]
        st.session_state["pending_query_input"] = None
        st.rerun()

    if st.session_state.get("dataset_signature") != dataset_signature:
        try:
            dataset, summary = load_dataset_from_upload(uploaded_file)
        except Exception as exc:
            st.error(f"工作簿加载失败：{exc}")
            return
        st.session_state["dataset_signature"] = dataset_signature
        st.session_state["dataset"] = dataset
        st.session_state["summary"] = summary
        st.session_state["agent_session"] = PulseAgentSession(dataset, summary, llm_config=llm_config)
        st.session_state["conversation_history"] = []
        if "query_input" not in st.session_state:
            st.session_state["query_input"] = DEMO_FLOWS["上下文跟问演示"][0]

    if "dataset" not in st.session_state or "summary" not in st.session_state:
        try:
            dataset, summary = load_dataset_from_upload(uploaded_file)
        except Exception as exc:
            st.error(f"工作簿加载失败：{exc}")
            return
        st.session_state["dataset"] = dataset
        st.session_state["summary"] = summary
        st.session_state["dataset_signature"] = dataset_signature

    if "agent_session" not in st.session_state:
        st.session_state["agent_session"] = PulseAgentSession(
            st.session_state["dataset"],
            st.session_state["summary"],
            llm_config=llm_config,
        )

    st.session_state.setdefault("conversation_history", [])

    dataset = st.session_state["dataset"]
    summary = st.session_state["summary"]
    agent_session = st.session_state["agent_session"]

    max_start = max(int(dataset.duration_seconds) - window_duration, 0)
    window_start = min(window_start, max_start)

    if run_clicked:
        try:
            run = agent_session.run(query)
            st.session_state["last_query"] = query
            st.session_state["last_run"] = run
            st.session_state["conversation_history"].append(
                {"turn_index": str(run.turn_index), "query": query, "answer": run.final_answer}
            )
            st.session_state.pop("last_run_error", None)
        except Exception as exc:
            st.session_state["last_run_error"] = str(exc)

    if "last_run_error" in st.session_state:
        st.error(st.session_state["last_run_error"])

    run = st.session_state.get("last_run")
    if run is None:
        render_history(st.session_state.get("conversation_history", []))
        return

    render_answer_card(run.final_answer, run.turn_index)
    render_context_resolution(run)

    chart_query = st.session_state.get("last_query", query)
    visual_intent, _ = infer_visual_intent(chart_query, run)
    chart_title, chart_caption, figure = pick_chart(
        chart_query,
        run,
        dataset,
        summary,
        top_k=top_k,
        window_start=float(window_start),
        window_duration=float(window_duration),
    )

    metric_cols = st.columns(6)
    with metric_cols[0]:
        render_metric_card("模型", llm_config.model)
    with metric_cols[1]:
        render_metric_card("轮次", str(run.turn_index))
    with metric_cols[2]:
        render_metric_card("任务意图", visual_intent)
    with metric_cols[3]:
        render_metric_card("首工具", run.first_tool_name or "N/A")
    with metric_cols[4]:
        render_metric_card("工具数", str(len(run.steps)))
    with metric_cols[5]:
        render_metric_card("总耗时", f"{run.total_latency_seconds:.2f}s")

    st.markdown("")
    col_left, col_right = st.columns([0.95, 1.05])

    with col_left:
        tab_trace, tab_structured, tab_history = st.tabs(["执行轨迹", "结构化结果", "对话历史"])
        with tab_trace:
            render_trace(run)
        with tab_structured:
            render_structured_result(run)
        with tab_history:
            render_history(st.session_state.get("conversation_history", []))

    with col_right:
        st.subheader(chart_title)
        st.caption(chart_caption)

        image_buffer = io.BytesIO()
        figure.savefig(image_buffer, format="png", dpi=180, bbox_inches="tight")
        image_buffer.seek(0)

        markdown_content = build_run_markdown(run, chart_title, chart_caption)
        json_content = json.dumps(
            build_export_payload(run, chart_title, chart_caption),
            ensure_ascii=False,
            indent=2,
        )

        export_col1, export_col2, export_col3 = st.columns(3)
        with export_col1:
            st.download_button(
                "导出 Markdown",
                data=markdown_content,
                file_name=f"pulse_agent_turn_{run.turn_index}.md",
                mime="text/markdown",
                width="stretch",
            )
        with export_col2:
            st.download_button(
                "导出 JSON",
                data=json_content.encode("utf-8"),
                file_name=f"pulse_agent_turn_{run.turn_index}.json",
                mime="application/json",
                width="stretch",
            )
        with export_col3:
            st.download_button(
                "导出图表 PNG",
                data=image_buffer.getvalue(),
                file_name=f"pulse_agent_turn_{run.turn_index}.png",
                mime="image/png",
                width="stretch",
            )
        st.pyplot(figure, clear_figure=False, width="stretch")
        plt.close(figure)

    st.markdown("")
    overview_cols = st.columns(4)
    with overview_cols[0]:
        render_metric_card("时长", f"{dataset.duration_seconds:.2f} 秒")
    with overview_cols[1]:
        render_metric_card("采样率", f"{dataset.sampling_rate_hz:.2f} Hz")
    with overview_cols[2]:
        render_metric_card("通道数", str(dataset.channels.shape[1]))
    with overview_cols[3]:
        render_metric_card("采样点数", str(len(dataset.time)))

    st.subheader("优质通道排名")
    st.dataframe(summary.head(10), width="stretch")


if __name__ == "__main__":
    main()
