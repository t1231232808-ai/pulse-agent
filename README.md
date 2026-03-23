# PulseAgent

PulseAgent 是一个基于 LlamaIndex 的多通道脉搏波分析项目。系统将自然语言问题映射到本地信号分析工具，结合上下文记忆、轻量索引检索和可视化展示，输出分析结论、执行轨迹和证据图。

## 功能概览

- 基于 `ReActAgent` 的工具决策
- 基于 `FunctionTool` 的本地分析能力封装
- 基于 `ChatMemoryBuffer` 和结构化上下文状态的多轮记忆
- 基于 `SimpleKeywordTableIndex` 的轻量索引与检索
- 基于 `Streamlit` 的交互式 Web 界面
- 结果导出为 Markdown、JSON 和 PNG

## 系统架构

当前项目已使用的 LlamaIndex 组件包括：

- `LLM`：`OpenAILike`
- `Agent`：`ReActAgent`
- `Tool`：`FunctionTool`
- `Memory`：`ChatMemoryBuffer`
- `Index`：`SimpleKeywordTableIndex`
- `Retriever`：基于索引的轻量检索
- `Workflow Runtime`：`agent.workflow`

项目中的主要工具包括：

- `dataset_overview`
- `top_channels`
- `channel_detail`
- `compare_channels`
- `channel_similarity`
- `experiment_search`
- `indexed_channel_search`

## 项目结构

```text
AIPWA/
|-- Pulse Wave.xlsx
|-- README.md
|-- requirements.txt
|-- .env.example
|-- quickstart.md
|-- eval_cases.json
`-- pulse_agent/
    |-- __init__.py
    |-- agent.py
    |-- data_loader.py
    |-- eval_cli.py
    |-- indexing.py
    |-- reporting.py
    |-- signal_tools.py
    `-- web_app.py
```

关键文件：

- [agent.py](/d:/tcj/Desktop/AIPWA/pulse_agent/agent.py)
- [indexing.py](/d:/tcj/Desktop/AIPWA/pulse_agent/indexing.py)
- [signal_tools.py](/d:/tcj/Desktop/AIPWA/pulse_agent/signal_tools.py)
- [reporting.py](/d:/tcj/Desktop/AIPWA/pulse_agent/reporting.py)
- [web_app.py](/d:/tcj/Desktop/AIPWA/pulse_agent/web_app.py)

## 安装

```bash
pip install -r requirements.txt
```

## 配置

项目支持以下配置项：

```text
DASHSCOPE_API_KEY
PULSE_AGENT_BASE_URL
PULSE_AGENT_MODEL
```

推荐在 Windows 中使用用户环境变量或系统环境变量进行配置。

### 方式一：图形界面配置

打开：

`控制面板 -> 系统 -> 高级系统设置 -> 环境变量`

新增以下变量：

```text
DASHSCOPE_API_KEY=你的真实百炼 Key
PULSE_AGENT_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
PULSE_AGENT_MODEL=qwen-plus
```

### 方式二：命令行配置

```cmd
setx DASHSCOPE_API_KEY "你的真实百炼 Key"
setx PULSE_AGENT_BASE_URL "https://dashscope.aliyuncs.com/compatible-mode/v1"
setx PULSE_AGENT_MODEL "qwen-plus"
```

执行后需要重新打开终端。

### 方式三：本地 `.env`

也可以复制模板文件：

```powershell
Copy-Item .env.example .env
```

然后在 `.env` 中填写：

```text
DASHSCOPE_API_KEY=你的真实百炼 Key
PULSE_AGENT_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
PULSE_AGENT_MODEL=qwen-plus
```

说明：

- `.env` 仅用于本地开发，不应提交到版本库
- `.env.example` 仅保留模板，不应包含真实密钥

## 启动

```powershell
.\.venv\Scripts\python.exe -m streamlit run pulse_agent/web_app.py
```

或者：

```bash
python -m streamlit run pulse_agent/web_app.py
```

## CLI 用法

```bash
python -m pulse_agent.agent_cli --input "Pulse Wave.xlsx" --query "比较 Ch3 和 Ch18"
```

```bash
python -m pulse_agent.cli --input "Pulse Wave.xlsx" --output-dir outputs
```

## 评测

运行固定评测集：

```bash
python -m pulse_agent.eval_cli --input "Pulse Wave.xlsx" --cases eval_cases.json
```

## 示例问题

- `先概览这份数据，再给我前 3 个最值得关注的通道`
- `那比较前两个`
- `再对更好的那个做一次参数实验`
- `用索引检索和高质量通道相关的内容`
- `再比较检索结果里前两个通道`
- `比较 Ch23、Ch24、Ch18 的相似性，并推荐一个最值得继续分析的通道`

## 设计说明

该项目采用“模型负责决策，工具负责计算”的设计：

- 模型负责理解问题、选择工具和组织回答
- 本地工具负责信号处理、质量评估、参数实验和索引检索
- Memory 负责保存多轮上下文
- UI 负责展示回答、解析依据、执行轨迹和图表

这种设计可以降低模型直接生成数值结论带来的不确定性，同时保留自然语言交互能力。

## 快速体验

可参考 [quickstart.md](/d:/tcj/Desktop/AIPWA/quickstart.md) 进行最小运行和功能验证。

## 已知问题

- 当前 UI 中仍有少量历史中文文案编码问题，后续可继续统一清理
- 当前索引检索是轻量关键词索引，不是完整 RAG
- 当前 Memory 主要覆盖单会话上下文，不包含跨会话持久化
- 部分功能依赖外部 LLM 服务，网络或密钥异常会影响运行

## Roadmap

- 增加回答质量评测，而不仅仅是工具命中率
- 增强 Memory 展示和记忆更新策略
- 增加一键部署或启动脚本
- 增加 MCP Server 暴露能力
- 增加更完整的文档索引或向量检索方案

## License

本项目采用 [MIT License](/d:/tcj/Desktop/AIPWA/LICENSE)。

## 后续可扩展方向

- 增加回答质量评测，而不仅仅是工具命中率
- 增强 Memory 展示和记忆更新策略
- 增加一键部署或启动脚本
- 增加 MCP Server 暴露能力
