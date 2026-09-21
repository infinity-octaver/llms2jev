# CLI 与 MCP：从安装到真实本地推理

本指南对应源码中的 **0.3.0.dev1**。PyPI **0.2.2 尚不包含**新增的
`llm2jev` 客户端与 `llm2jev-mcp`。本次只提交开发版本，没有发布新的 PyPI 版本。

## 1. 安装当前源码

以下完整流程使用 Python 3.12 和 uv；CLI 本身兼容 Python 3.8，MCP SDK 2.x
要求 Python 3.10+。MCP 是可选依赖，不会提高核心库的最低 Python 版本。

```bash
git clone https://github.com/Qingbolan/llm2jev-releases.git
cd llm2jev-releases
uv sync --python 3.12 --extra server --extra mcp --group dev
uv run --no-sync llm2jev --help
uv run --no-sync llm2jev-serve --help
uv run --no-sync llm2jev-mcp --help
```

| 命令 | 职责 |
| --- | --- |
| `llm2jev-serve` | 启动连接 Ollama 的 HTTP 决策服务 |
| `llm2jev health` | 查询服务进程是否存活 |
| `llm2jev models` | 查询该服务对外提供的模型别名 |
| `llm2jev evaluate` | 从文件或 stdin 读取 JSON，请求决策并输出 JSON |
| `llm2jev-mcp` | 通过 stdio 提供三个 MCP 工具，调用已运行的 HTTP 服务 |

只需 HTTP 客户端时可安装源码的 `client` extra。`mcp` extra 在 Python 3.8/3.9
不会安装 SDK，执行 MCP 命令会明确提示升级解释器，不能把 extras 安装成功当作 MCP 可用。

## 2. 准备模型与服务

先安装 [Ollama](https://ollama.com/)，在终端 A 启动守护进程（桌面应用已经启动
Ollama 时无需重复启动）：

```bash
ollama serve
```

在另一个终端下载模型；已经存在时直接使用：

```bash
ollama pull llama3.2:1b
ollama list
```

在项目目录的终端 B 启动决策服务：

```bash
export LLM2JEV_API_KEY='local-demo-key-change-me'
uv run --no-sync llm2jev-serve \
  --model llama3.2:1b \
  --served-model-name local-model \
  --ollama-host http://127.0.0.1:11434 \
  --host 127.0.0.1 \
  --port 30000
```

`llama3.2:1b` 是实际 Ollama 模型；`local-model` 是请求使用的服务别名。服务不会
自动启动 Ollama 或下载模型。密钥是本地 HTTP 服务的 Bearer 凭据，与 PyPI 无关。
配置密钥后，健康检查和模型列表也需要认证。

## 3. 通过 CLI 完成首次推理

在项目目录的终端 C 设置相同凭据。环境变量不会自动跨终端传递：

```bash
export LLM2JEV_API_KEY='local-demo-key-change-me'
export LLM2JEV_URL='http://127.0.0.1:30000'
uv run --no-sync llm2jev health
uv run --no-sync llm2jev models
uv run --no-sync llm2jev evaluate --file examples/triage-request.json > result.json
python3 -m json.tool result.json
```

`health` 返回 `{"status":"ok"}` 只代表进程存活。只有一次成功的 `evaluate`
才能验证当前模型、标签配置与服务链路能执行推理。

请求文件包含客户配送消息以及部门 Choice、紧急程度 Score、配送条件 Noul。
需要评估 3 + 3 + 1 = 7 个候选。结果为真实模型输出，不能预先保证分类正确。

CLI 也支持管道：

```bash
cat examples/triage-request.json | uv run --no-sync llm2jev evaluate
```

成功时 stdout 只有一份 JSON；失败时错误写到 stderr，退出码为 1，命令参数错误
退出码为 2。自动化脚本应检查退出码，不能把空输出当作一个否定判断。

### HTTP 客户端参数

连接参数放在子命令之后，例如 `llm2jev models --url http://127.0.0.1:31000`。

| 参数 | 默认值 | 行为 |
| --- | --- | --- |
| `--url` | `LLM2JEV_URL` 或 `http://127.0.0.1:30000` | LLM2Jev 服务地址，允许部署路径前缀 |
| `--api-key` | `LLM2JEV_API_KEY` | 显式参数覆盖环境变量 |
| `--timeout` | `180` | 单次 HTTP 操作超时，单位秒 |
| `evaluate --file` | `-` | UTF-8 JSON 文件；`-` 表示 stdin |

URL 不允许内嵌用户名、密码、查询参数或 fragment；客户端不会跟随重定向。
客户端只访问配置的决策服务，不代理 Ollama 的整个 API。

### 模型服务参数

| 参数 | 默认值 | 行为 |
| --- | --- | --- |
| `--model` | 必填 | Ollama 已安装的模型 |
| `--served-model-name` | 实际模型名称 | 对外别名 |
| `--ollama-host` | `http://localhost:11434` | Ollama 地址 |
| `--host` / `--port` | `127.0.0.1` / `30000` | 服务监听地址 |
| `--timeout` | `120` | 上游 Ollama 请求超时，单位秒 |
| `--yes-label` / `--no-label` | `yes` / `no` | 精确 token 标签 |
| `--api-key` | `LLM2JEV_API_KEY` | 本服务认证，不转发给 Ollama |

客户端超时覆盖一整个评估请求；服务超时作用于上游请求。候选很多时，应根据
实际耗时增加客户端超时，而不是把两个参数理解为相同范围。

## 4. 直接使用 HTTP

CLI 与普通 HTTP 客户端使用同一协议：

```bash
curl --fail-with-body "$LLM2JEV_URL/v1/systemone" \
  -H "Authorization: Bearer $LLM2JEV_API_KEY" \
  -H 'Content-Type: application/json' \
  --data-binary @examples/triage-request.json
```

`questions` 用名称标识结果，每项定义 `type`、`instructions`，并按需要提供 `criteria`。

| 问题 | 输入 criteria | 消费结果 |
| --- | --- | --- |
| Choice | 选项名到含义的对象 | `answers.department.choice` 和 `probabilities` |
| Score | 按等级排列的列表 | `answers.urgency.score` 和 `probabilities` |
| Noul | 仅 instructions 即可；也可定义显式 true/false 条件 | `answers.delivery.noul` |

Score 返回从 0 开始的等距等级期望值。Choice/Score 的 confidence 是分布集中度，
不是经校准的正确率。应用负责阈值、人工复核和业务操作。参见[协议语义](../concepts.md)。

## 5. 通过 MCP 连接助手

```text
MCP 客户端 → stdio → llm2jev-mcp → HTTP → llm2jev-serve → Ollama
```

MCP 进程拥有一条 HTTP 会话，所有工具借用该会话；退出时关闭连接。它不加载模型、
不启动 HTTP 服务，也不下载模型。客户端通过 stdout/stdin 传输协议，服务日志不得写入 stdout。

| MCP 工具 | 输入 | 结果 |
| --- | --- | --- |
| `service_health` | 无 | 服务存活信息，不代表模型就绪 |
| `list_models` | 无 | 服务模型列表 |
| `evaluate_decisions` | `state` 与 `questions` | 决策结果及真实 token 用量 |

`state` 可为文本、JSON 对象或数组。模型名称由桥接启动配置决定，不由每个工具调用选择。
MCP SDK 2.x 将本项目的字典返回值封装为 **`structured_content.result`**；其中的
`answers` 与 CLI 的 JSON 保持一致。工具失败返回 `is_error=true`，没有合成概率或重试猜测。

### 手动协议验证

保持终端 A、B 运行，在终端 C：

```bash
uv run --no-sync python examples/mcp_evaluate.py \
  --url http://127.0.0.1:30000 \
  --file examples/triage-request.json
```

示例会使用当前 Python 启动真实 stdio 子进程，完成 MCP 握手、工具发现和调用。
输出包含工具列表及结构化结果。这比单独执行 `llm2jev-mcp --help` 多验证了完整协议链路。

直接运行 `uv run --no-sync llm2jev-mcp --model local-model` 后等待输入是正常行为，
它不是聊天终端；通常应由 MCP 客户端负责启动。

### 客户端配置

支持 `mcpServers` 配置结构的客户端可使用下面模板。把 executable 换成源码环境中
`.venv/bin/llm2jev-mcp` 的绝对路径，不依赖 GUI 进程是否继承 shell PATH。

```json
{
  "mcpServers": {
    "llm2jev": {
      "command": "/absolute/path/llm2jev-releases/.venv/bin/llm2jev-mcp",
      "args": ["--url", "http://127.0.0.1:30000", "--model", "local-model"],
      "env": {"LLM2JEV_API_KEY": "local-demo-key-change-me"}
    }
  }
}
```

不同客户端配置位置可能不同；此模板不宣称所有客户端使用相同配置文件。
MCP 命令支持客户端的 `--url`、`--api-key`、`--timeout`，以及
`--model`（默认 `LLM2JEV_MODEL`，未设置则为 `local-model`）。目前只提供 stdio，
没有新增可直接公开部署的 MCP HTTP 端口。

可要求助手：

> 调用 evaluate_decisions，判断 “My package has not arrived.” 是否属于配送问题。
> questions 使用 delivery: {type: noul, instructions: Is this a delivery issue?}。
> 展示概率和 token 用量，不执行任何业务操作。

SDK 使用 [MCP Python SDK 2.x](https://github.com/modelcontextprotocol/python-sdk)，
安装约束为 `mcp>=2.2,<3`。前一版聊天教程的 v1 FastMCP 临时桥接脚本无需继续维护，
不要把 `<2` 安装约束与这里的代码混用。

## 6. 常见问题与执行边界

| 现象 | 排查方向 |
| --- | --- |
| 新命令不存在 | 当前 PyPI 0.2.2 没有此功能；安装本指南对应源码环境 |
| 401 | 检查 CLI/MCP 环境中的密钥与服务配置是否一致 |
| 404 | 检查请求的 model 与 served-model-name 是否一致 |
| 422 或 Invalid decision request | 检查字段、问题类型、criteria 和 JSON 数据类型 |
| 500 / Scoring failed | Ollama 不可达、模型不可用、标签缺失或模型执行失败；不会返回推测概率 |
| MCP 提示 Python 版本 | 用 Python 3.10+ 的环境安装 mcp extra |
| MCP 未发现工具 | 检查绝对路径、依赖及客户端日志；先运行 stdio 验证示例 |
| 超时 | 先减少候选并测一次真实请求，再按工作负载配置超时 |
| 类型正确但答案错误 | 协议正确不等于模型准确；在标注数据上评估提示词、模型和阈值 |

Ollama 为获得标签 logprobs，每个候选请求生成一个 token；不是零生成。
大小写和空白影响标签匹配，缺少任一标签会明确失败。这里不缓存候选前缀、不声称
普遍提速，也不把 MCP 接入当作模型质量提升。[实际验证记录](../reports/cli-mcp-validation.md)。
