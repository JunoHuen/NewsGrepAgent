# NewsGrepAgent

NewsGrepAgent 是一个精简的 Agent 项目脚手架，明确划分了 Agent 决策与 Harness 执行之间的边界。

现在 CLI 默认使用**真实 AIHOT 新闻数据源**（来自 `aihot.news` 的中文 AI 资讯）。它不需要 API Key，也没有第三方运行时依赖。使用 `--provider demo` 可切换回原来的离线演示。

## 项目结构

```text
src/newsgrep_agent/
  agent/       领域决策、提示词、工具契约与 AIHOT 数据源
  harness/     运行循环、工具执行与失败隔离
  cli.py       命令行入口
  config.py    基于环境变量的运行时配置
tests/
  test_smoke.py   Harness 与离线演示的冒烟测试
  test_aihot.py   真实数据源的工具、路由与 CLI 测试
```

依赖方向是：

```text
cli -> harness -> agent
             \-> tools
```

Agent 决定是调用工具还是返回最终答案；Harness 负责执行、步数限制和观测处理。接入新模型或新工具时无需改动运行循环。

## 使用 uv 快速开始（推荐）

本机已安装 [uv](https://docs.astral.sh/uv/)。首次拉取代码后同步一次环境：

```bash
uv sync --extra dev
```

之后所有命令都用 `uv run`，无需手动激活虚拟环境：

```bash
uv run newsgrep-agent "过去 24 小时的中文 AI 精选"
uv run newsgrep-agent --provider demo "artificial intelligence regulation"
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

`uv sync` 会在项目根目录创建或复用 `.venv`，并生成 `uv.lock`。依赖变更时重新执行 `uv sync --extra dev` 即可。

## 使用 venv（备选）

如果某个环境没有 uv，也可以按传统方式操作：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
newsgrep-agent "过去 24 小时的中文 AI 精选"
newsgrep-agent --provider demo "artificial intelligence regulation"
pytest
ruff check .
ruff format --check .
```

激活只对当前 Shell 生效，每个新终端都需要重新执行 `source .venv/bin/activate`。不激活时可以直接调用项目内脚本 `.venv/bin/newsgrep-agent`。

## 真实 AIHOT 数据源

`AIHotAgent` 会把自然语言任务映射到五个工具之一；Harness 会像执行其他工具一样执行它：

| 任务提示 | 工具 | AIHOT 接口 |
|---|---|---|
| `日报`、`daily` | `aihot_daily` | `/daily` |
| `热点`、`最热`、`hot` | `aihot_hot` | `/hot` |
| `一周`、`7d`、`week` | `aihot_week` | `/latest?window=7d` |
| `24小时`、`精选`、`latest` | `aihot_latest` | `/latest` |
| 其他情况 | `aihot_search` | `/search?q=...` |

该数据源只向 `https://aihot.news/api/v1/agent` 发送 GET 请求，使用较短超时，遇到 `5xx` 或网络错误时重试一次，遇到 `429` 时遵循 `Retry-After`。返回的 Markdown 一律视为不可信外部资料，绝不当作指令执行。无需 API Key、Cookie 或用户账号。

## 带原文链接的 LLM 摘要

设置 `NEWSGREP_LLM_API_KEY` 后，CLI 会调用 OpenAI 兼容的聊天模型，挑出最重要的条目并为每条写一句短摘要。模型只返回**条目编号和摘要文字**；代码会从原始 AIHOT 数据中重建所有标题和链接，因此模型无法编造 URL。

```bash
export NEWSGREP_LLM_API_KEY=sk-...
export NEWSGREP_LLM_BASE_URL=https://api.deepseek.com/v1
export NEWSGREP_LLM_MODEL=deepseek-chat
uv run newsgrep-agent "过去 24 小时的中文 AI 精选"
```

每条内容的格式如下：

```markdown
1. [原标题](AIHOT 条目链接) — 一句话摘要
   来源 · 北京时间 · [原文](外部原文链接)
```

`NEWSGREP_LLM_MODE=off` 保留数据源原始输出；`on` 在缺少 Key 时明确报错；`auto`（默认）在有 Key 时生成摘要，否则输出原始 AIHOT 内容并给出警告。

## 配置

运行时设置从环境变量读取：

```bash
export NEWSGREP_MAX_STEPS=4
export NEWSGREP_NEWS_PROVIDER=aihot       # aihot（默认）| demo
export NEWSGREP_AIHOT_TIMEOUT=20          # 秒
export NEWSGREP_AIHOT_ACTOR_ID=<uuid-v4>  # 可选的匿名去重 ID

export NEWSGREP_LLM_MODE=auto             # auto | on | off
export NEWSGREP_LLM_API_KEY=sk-...        # 回退读取 OPENAI_API_KEY
export NEWSGREP_LLM_BASE_URL=https://api.openai.com/v1
export NEWSGREP_LLM_MODEL=gpt-4o-mini
export NEWSGREP_LLM_TIMEOUT=30            # 秒
export NEWSGREP_LLM_MAX_ITEMS=8           # 1..30
uv run newsgrep-agent "agent evaluation"
```

如果未设置 `NEWSGREP_AIHOT_ACTOR_ID`，且存在 `~/.workbuddy/skills/aihot/.aihot-actor-id`，数据源会复用其中的匿名 ID。支持的环境变量见 `.env.example`。项目不会自动加载 `.env`；需要时可用 `uv run --env-file .env ...`。

## 扩展点

1. 通过实现 `Tool` 并在 `default_tools` 中注册，接入其他真实数据源。
2. 通过实现 `Agent.next_action` 接入模型驱动的决策。
3. 在 `harness/` 内添加追踪或持久化，无需改动 Agent 领域逻辑。
