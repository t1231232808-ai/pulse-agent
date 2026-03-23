from __future__ import annotations

from typing import List

import pandas as pd
from llama_index.core.llms.llm import LLM
from llama_index.core import Document, SimpleKeywordTableIndex
from llama_index.core.indices.keyword_table.base import KeywordTableRetrieverMode


def _build_channel_document(row: pd.Series) -> Document:
    channel = str(row["channel"])
    quality_score = float(row["quality_score"])
    if quality_score >= 75:
        quality_tag = "高质量 优质 高分 值得关注"
    elif quality_score >= 65:
        quality_tag = "中等质量 可进一步分析"
    else:
        quality_tag = "较低质量 一般"

    text = (
        f"Channel summary for {channel}. "
        f"通道摘要：{channel}。"
        f"Channel name: {channel}. "
        f"质量标签 quality tier: {quality_tag}. "
        f"质量分 quality score: {quality_score:.2f}. "
        f"估计心率 estimated heart rate: {float(row['heart_rate_bpm']):.2f} bpm. "
        f"主频 dominant frequency: {float(row['dominant_frequency_hz']):.3f} Hz. "
        f"幅值范围 amplitude range: {float(row['amplitude_range']):.3f}. "
        f"峰值数量 peak count: {int(row['peak_count'])}. "
        f"峰间距标准差 peak interval std: {float(row['peak_interval_std']):.4f} seconds. "
        f"缺失比例 missing ratio: {float(row['missing_ratio']):.4f}. "
        f"这个通道可用于排序、检索、索引查询和后续分析。"
    )
    return Document(text=text, metadata={"channel": channel})


def build_summary_index(summary: pd.DataFrame, llm: LLM) -> SimpleKeywordTableIndex:
    documents = [_build_channel_document(row) for _, row in summary.iterrows()]
    return SimpleKeywordTableIndex.from_documents(documents, llm=llm)


def _expand_query(query: str) -> str:
    expanded = query
    replacements = {
        "高质量": "high quality quality score top quality 优质 高分",
        "优质": "high quality top quality 优质",
        "质量": "quality quality score",
        "心率": "heart rate bpm",
        "主频": "dominant frequency",
        "频率": "frequency",
        "幅值": "amplitude range",
        "缺失": "missing ratio missing",
        "峰值": "peak count",
        "索引": "index retrieval search",
        "检索": "retrieve retrieval search",
        "查找": "retrieve search",
    }
    for zh, en in replacements.items():
        if zh in expanded:
            expanded = f"{expanded} {en}"
    return expanded


def retrieve_summary_context(index: SimpleKeywordTableIndex, query: str, top_k: int = 3) -> list[dict[str, str]]:
    retriever = index.as_retriever(
        retriever_mode=KeywordTableRetrieverMode.SIMPLE,
        similarity_top_k=max(1, int(top_k)),
    )
    results = retriever.retrieve(_expand_query(query))

    contexts: List[dict[str, str]] = []
    for item in results[:top_k]:
        node = item.node
        channel = str(node.metadata.get("channel", "Unknown"))
        contexts.append(
            {
                "channel": channel,
                "text": node.get_content(),
            }
        )
    return contexts
