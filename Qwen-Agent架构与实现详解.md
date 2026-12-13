# Qwen-Agent 架构与实现详解

> 目标：读完之后，你既能理解 Qwen-Agent 每一层是如何搭起来的，也能照着同样思路从零复现一个自己的 Agent 框架。
>
> 阅读方式：文中所有 `文件名` 都是可点击链接（`file:///` 协议），点击即可跳转到仓库中的对应源码位置；带 `#Lxx-Lyy` 的链接会直接定位到某段实现。

---

## 目录

1. [一句话看懂 Qwen-Agent](#1-一句话看懂-qwen-agent)
2. [分层架构总览](#2-分层架构总览)
3. [目录结构与职责](#3-目录结构与职责)
4. [第 0 层：数据结构（Message / ContentItem）](#4-第-0-层数据结构message--contentitem)
5. [第 1 层：LLM 抽象层](#5-第-1-层llm-抽象层)
6. [第 2 层：工具（Tool）抽象层](#6-第-2-层工具tool抽象层)
7. [第 3 层：Agent 基类](#7-第-3-层agent-基类)
8. [Function Calling 适配层（最关键的一环）](#8-function-calling-适配层最关键的一环)
9. [Agent 家族与工作流](#9-agent-家族与工作流)
10. [多智能体：Hub / Router / GroupChat](#10-多智能体hub--router--groupchat)
11. [一次完整调用的时序（数据如何在各层流动）](#11-一次完整调用的时序数据如何在各层流动)
12. [从零复现一个 Agent 框架](#12-从零复现一个-agent-框架)
13. [扩展点与设计小结](#13-扩展点与设计小结)

---

## 1. 一句话看懂 Qwen-Agent

Qwen-Agent 的核心思想可以用一句话概括：

> **Agent = LLM + Tools + 一套「循环」工作流（Workflow）。**

- **LLM**：负责理解、决策、生成文本或「调用哪个工具」。
- **Tools**：把外部世界的能力（搜索、代码执行、RAG、MCP）封装成统一接口。
- **Workflow**：由 `_run()` 方法定义的循环——反复「问 LLM → 若它要求调用工具就执行工具 → 把结果再喂回 LLM」，直到不再需要工具为止。

整个框架就是围绕这三个概念，做了一套**统一的抽象 + 注册机制 + 消息协议**，使得任意模型、任意工具、任意编排方式都能组合在一起。

---

## 2. 分层架构总览

Qwen-Agent 是一套自上而下的分层结构，上层只依赖下层的接口，具体实现可以随时替换：

```
┌────────────────────────────────────────────────────────────┐
│  应用/交互层   examples/      GUI(WebUI)      qwen_server/    │
├────────────────────────────────────────────────────────────┤
│  Agent 编排层  Agent / BasicAgent / FnCallAgent / Assistant  │
│               ReActChat / TIRMathAgent / GroupChat / Router  │
│               Memory(RAG) / DocQA / Writing ...              │
├────────────────────────────────────────────────────────────┤
│  能力层        Tools (BaseTool + 注册表)   Memory/Retrieval   │
│  Tools: code_interpreter, doc_parser, image_gen, web_search, │
│         retrieval, python_executor, MCP...                   │
├────────────────────────────────────────────────────────────┤
│  LLM 抽象层    BaseChatModel + LLM_REGISTRY + get_chat_model │
│               BaseFnCallModel(函数调用适配) → 各厂商实现      │
├────────────────────────────────────────────────────────────┤
│  协议/数据层   schema.py: Message / ContentItem / FunctionCall│
│               utils: token 截断、多模态格式化、重试等          │
└────────────────────────────────────────────────────────────┘
```

用面向对象的语言描述继承关系：

```
Agent (ABC, 定义 run/_run 协议)                      ← qwen_agent/agent.py
 ├── BasicAgent        （纯 LLM，无工具）
 ├── FnCallAgent       （function calling 循环）
 │    ├── Assistant     （在 FnCallAgent 上叠加 RAG）
 │    │    └── Router   （+ MultiAgentHub，多智能体路由）
 │    ├── ReActChat    （文本 ReAct 循环）
 │    └── TIRMathAgent （用代码执行做推理）
 ├── Memory            （文件管理 / RAG，本身也是一个 Agent）
 ├── GroupChat         （Agent + MultiAgentHub，群聊编排）
 └── UserAgent         （占位「人类」角色）

BaseChatModel (ABC, 定义 chat 协议)                   ← qwen_agent/llm/base.py
 └── BaseFnCallModel （函数调用 prompt 适配）
      ├── QwenChatAtDS / QwenVLChatAtDS ... （DashScope 原生）
      └── TextChatAtOAI / TextChatAtAzure  （OpenAI 兼容）

BaseTool (ABC, 定义 call 协议)                        ← qwen_agent/tools/base.py
 └── CodeInterpreter / Retrieval / DocParser / WebSearch / ...
```

---

## 3. 目录结构与职责

核心代码全部在 [qwen_agent/](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent) 目录下：

| 目录 / 文件 | 职责 |
| --- | --- |
| [agent.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agent.py) | Agent 抽象基类与最小实现 BasicAgent |
| [multi_agent_hub.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/multi_agent_hub.py) | 多智能体容器的抽象约束 |
| [settings.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/settings.py) | 全局默认参数（token 上限、调用次数、工作目录等） |
| [llm/](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm) | LLM 抽象、注册、各厂商实现、function calling 适配 |
| [llm/schema.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/schema.py) | 消息协议：Message / ContentItem / FunctionCall |
| [tools/](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/tools) | 工具抽象与内置工具、MCP 接入 |
| [memory/](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/memory) | RAG 记忆：把文件检索结果拼进对话 |
| [agents/](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents) | 各种具体 Agent 实现 |
| [utils/](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/utils) | tokenizer、多模态格式化、并行执行、美化输出 |
| [gui/](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/gui) | 基于 Gradio 的 Web UI |

---

## 4. 第 0 层：数据结构（Message / ContentItem）

一切从「消息」开始。整个框架内部统一用一套数据结构表达对话，见 [llm/schema.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/schema.py)。

### 4.1 Message —— 对话的最小单位

```python
class Message(BaseModelCompatibleDict):
    role: str                                        # system / user / assistant / function
    content: Union[str, List[ContentItem]]           # 文本或多模态内容列表
    reasoning_content: Optional[...] = None          # 思维链（如 Qwen 的 thinking）
    name: Optional[str] = None                       # 哪个 agent/工具
    function_call: Optional[FunctionCall] = None     # 模型要求调用的工具
    extra: Optional[dict] = None                     # 附加信息（如 function_id）
```

定义见 [schema.py#L132-L164](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/schema.py#L132-L164)。

关键设计点：

- **同时兼容 dict 与对象**：`BaseModelCompatibleDict`（[L37-L66](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/schema.py#L37-L66)）让消息既能 `msg.role` 访问，也能 `msg['role']` 访问。这让框架内部用对象、对外用 dict 时都顺手。
- **role 只有 4 种**：`system / user / assistant / function`，由 `field_validator` 强校验（[L160-L164](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/schema.py#L160-L164)）。
- **工具调用与工具结果都变成消息**：模型说「我要调工具」→ 生成带 `function_call` 的 assistant 消息；工具执行结果 → 生成 role=`function` 的消息。这样「调用工具」这件事被归一化成了「追加消息」，循环逻辑就变得极其简单。

### 4.2 ContentItem —— 多模态内容单元

```python
class ContentItem(BaseModelCompatibleDict):
    text: Optional[str] = None
    image: Optional[str] = None
    file: Optional[str] = None
    audio: Optional[Union[str, dict]] = None
    video: Optional[Union[str, list]] = None
```

定义见 [schema.py#L80-L129](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/schema.py#L80-L129)，并通过 `check_exclusivity`（[L95-L111](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/schema.py#L95-L111)）保证「有且仅有一个字段被设置」。

`get_type_and_value() / type / value`（[L116-L129](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/schema.py#L116-L129)）提供了统一的类型访问方式。

### 4.3 FunctionCall —— 工具调用

```python
class FunctionCall(BaseModelCompatibleDict):
    name: str
    arguments: str      # 注意：这里是 JSON 字符串，还未解析
```

定义见 [schema.py#L69-L77](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/schema.py#L69-L77)。

> **复现启示**：第 0 层的意义是「统一语言」。只要所有模块都吃同一种 Message，上层就能自由组合。复刻时可以照抄这套「消息 + 内容块 + 工具调用」三件套。

---

## 5. 第 1 层：LLM 抽象层

入口文件 [llm/base.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/base.py)。

### 5.1 注册机制：让上层「按名字」拿模型

框架用一张注册表 + 装饰器解耦「模型类型」和「具体类」：

```python
LLM_REGISTRY = {}                    # 全局注册表              → L32

def register_llm(model_type):        # 装饰器：注册         → L35-L41
    def decorator(cls):
        LLM_REGISTRY[model_type] = cls
        return cls
    return decorator
```

见 [base.py#L32-L41](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/base.py#L32-L41)。

工厂函数 `get_chat_model(cfg)`（[llm/__init__.py#L31-L100](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/__init__.py#L31-L100)）负责根据配置找到对应类并实例化。它的推断逻辑很实用：

- 显式给了 `model_type` → 直接查表；
- 否则从 `model` / `model_server` 推断：含 `-vl` → 视觉模型；含 `-audio` → 音频模型；含 `qwen` → DashScope；`model_server` 是 http → 走 OpenAI 兼容。

> **复现启示**：注册表 + 工厂是让框架「可插拔」的关键。新增一个模型只写一个类 + 一行装饰器，不改任何上层代码。

### 5.2 BaseChatModel —— 所有模型的统一接口

抽象基类见 [base.py#L61-L339](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/base.py#L61-L339)。子类必须实现 4 个方法：

```python
def _chat_stream(...)             # 流式生成                 → L324-L331
def _chat_no_stream(...)          # 非流式生成               → L333-L339
def _chat_with_functions(...)     # 带函数的生成             → L304-L314
def _continue_assistant_response  # 续写（文本补全场景）      → L316-L322
```

而统一的对外接口是 `chat()`（[L118-L290](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/base.py#L118-L290)）。这是一个「模板方法」：把「预处理 → 调用 → 后处理 → 类型转换」的骨架固定下来，具体厂商只需填 4 个钩子。

`chat()` 内部做了这些事（顺序很重要）：

1. **归一化输入**：把 dict 消息统一转成 `Message` 对象（[L141-L151](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/base.py#L141-L151)）。
2. **缓存命中检查**：可选 `diskcache`，命中直接返回（[L156-L167](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/base.py#L156-L167)）。
3. **合并生成参数**：`generate_cfg` 与 `extra_generate_cfg` 合并，自动补 `seed`，自动判语言（中文→zh）（[L176-L184](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/base.py#L176-L184)）。
4. **输入 token 截断**：超长对话大致截断（[L190-L195](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/base.py#L190-L195)），实现见 `_truncate_input_messages_roughly`（[L602-L804](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/base.py#L602-L804)）——这段逻辑非常值得单独读，它按「轮次 → 步骤」逐级裁剪。
5. **决定是否进入 function calling 模式**：有 `functions` 就是 `fncall_mode`（[L197-L209](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/base.py#L197-L209)）。
6. **预处理消息**：`_preprocess_messages`，由子类自定义（比如把函数调用转成文本 prompt）。
7. **带重试地调用模型服务**：`retry_model_service_iterator` / `retry_model_service`（[L807-L875](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/base.py#L807-L875)），指数退避。
8. **后处理**：去 stop 词、解析函数调用、格式化。
9. **类型转换**：按输入类型决定返回 dict 还是 Message（[L392-L405](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/base.py#L392-L405)）。

> **复现启示**：`chat()` 这类「模板方法」把大量跨厂商的脏活（截断、重试、缓存、stop 词）集中在父类，子类保持极简。这是框架能同时支持 DashScope / OpenAI / Azure / 本地 vLLM 的秘诀。

### 5.3 一个具体实现：QwenChatAtDS

以 DashScope 为例 [llm/qwen_dashscope.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/qwen_dashscope.py)：

```python
@register_llm('qwen_dashscope')          # 注册            → L29
class QwenChatAtDS(BaseFnCallModel):
    def _chat_stream(self, messages, delta_stream, generate_cfg):   # → L37-L58
        messages = [msg.model_dump() for msg in messages]
        messages = self._conv_qwen_agent_messages_to_oai(messages)  # 转 OAI 格式
        response = dashscope.Generation.call(self.model, messages=messages, stream=True, **generate_cfg)
        return self._full_stream_output(response) if not delta_stream else self._delta_stream_output(response)
```

注意亮点：

- `_full_stream_output`（[L109-L120+](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/qwen_dashscope.py#L109-L120)）把流式 chunk **累积成「完整快照」** 再 yield（`stream=True, delta_stream=False`），这样上层每个时刻拿到的都是「截至目前完整回复」，便于对接前端 typewriter 效果与重试。
- `_conv_qwen_agent_messages_to_oai`（[base.py#L421-L450](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/base.py#L421-L450)）把框架内部的 `function_call` / `function` 消息翻转成 OpenAI 的 `tool_calls` / `tool` 格式。

---

## 6. 第 2 层：工具（Tool）抽象层

入口文件 [tools/base.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/tools/base.py)。

### 6.1 注册机制

和 LLM 完全对称：

```python
TOOL_REGISTRY = {}                          # → L24
def register_tool(name, allow_overwrite=False):   # → L44-L59
    def decorator(cls):
        ...
        cls.name = name
        TOOL_REGISTRY[name] = cls
        return cls
    return decorator
```

### 6.2 BaseTool —— 所有工具的统一接口

```python
class BaseTool(ABC):
    name: str = ''
    description: str = ''
    parameters: Union[List[dict], dict] = []     # 参数的 JSON Schema

    @abstractmethod
    def call(self, params: Union[str, dict], **kwargs):   # → L125-L138
        ...                                       # 每个工具自己实现
```

见 [base.py#L109-L191](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/tools/base.py#L109-L191)。几个关键成员：

- **`function` 属性**（[L164-L172](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/tools/base.py#L164-L172)）返回 `{name, description, parameters}`，正是喂给 LLM 的「函数签名」，且兼容 OpenAI 格式。
- **`_verify_json_format_args`**（[L140-L162](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/tools/base.py#L140-L162)）在调用前用 `jsonschema` 校验参数，避免脏参数打穿工具内部。
- **`file_access`**（[L188-L190](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/tools/base.py#L188-L190)）标记工具是否需要文件；需要的话由 Agent 层负责把消息里的文件喂给它。
- **`BaseToolWithFileAccess`**（[L193-L216](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/tools/base.py#L193-L216)）为「需要文件」的工具提供统一的工作目录与文件下载能力。

内置工具清单见 [tools/__init__.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/tools/__init__.py#L15-L30)：`code_interpreter`、`python_executor`、`doc_parser`、`retrieval`、`image_gen`、`image_search`、`web_search`、`web_extractor`、`amap_weather`、`storage` 等。

### 6.3 自定义工具（两步走）

```python
from qwen_agent.tools.base import BaseTool, register_tool

@register_tool('my_tool')
class MyTool(BaseTool):
    description = '这个工具做什么'
    parameters = {
        'type': 'object',
        'properties': {'a': {'type': 'string', 'description': '参数a'}},
        'required': ['a'],
    }
    def call(self, params, **kwargs):
        args = self._verify_json_format_args(params)
        return f'收到 {args["a"]}'
```

之后在创建 Agent 时把 `'my_tool'` 放进 `function_list` 即可，无需改框架任何代码。参见 [examples/assistant_add_custom_tool.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/examples/assistant_add_custom_tool.py)。

### 6.4 MCP 接入

[MCPManager](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/tools/mcp_manager.py#L31-L90) 是一个单例，内部另起一条事件循环线程跑 async MCP 客户端，把 MCP server 的工具动态注册成 `BaseTool`。所以在 `function_list` 里传一个 `{'mcpServers': {...}}` 配置即可使用外部 MCP 工具（见 [examples/assistant_qwen3.py#L64-L78](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/examples/assistant_qwen3.py#L64-L78)）。

---

## 7. 第 3 层：Agent 基类

入口文件 [agent.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agent.py)。这是整个框架的「心脏」。

### 7.1 基类定义

```python
class Agent(ABC):
    def __init__(self, function_list=None, llm=None,
                 system_message=DEFAULT_SYSTEM_MESSAGE, name=None, description=None, **kwargs):
        ...
```

见 [agent.py#L31-L69](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agent.py#L31-L69)。初始化做两件事：

1. `llm`：若是 dict 配置就 `get_chat_model(llm)` 实例化，否则直接用它（支持传入对象）。
2. `function_list`：逐个调用 `_init_tool` 构建 `self.function_map = {name: tool}`（[L212-L237](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agent.py#L212-L237)）。这里还统一处理了「字符串名字 / dict 配置 / Tool 对象 / MCP 配置」四种形态。

### 7.2 run() —— 统一对外入口（模板方法）

```python
def run(self, messages, **kwargs):
    # 1. 归一化输入为 List[Message]
    # 2. 自动判语言
    # 3. 把 self.system_message 插到最前面（或合并进已有 system）
    # 4. 调用子类的 _run()，逐条 yield
    # 5. 根据输入类型决定 yield dict 还是 Message
```

见 [agent.py#L78-L131](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agent.py#L78-L131)。这是与 LLM 层 `chat()` 完全一致的「模板方法」思想：**公共逻辑放基类，业务逻辑留在 `_run()`。**

注意 `system_message` 的处理（[L110-L122](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agent.py#L110-L122)）：如果用户没传 system，就插一条；如果传了，就把 agent 自己的 system_message 拼接进去——这样一个 Agent 的「人格」始终生效。

### 7.3 _run() —— 子类唯一必须实现的抽象方法

```python
@abstractmethod
def _run(self, messages: List[Message], lang: str = 'en', **kwargs) -> Iterator[List[Message]]:
    """定义这个 Agent 的完整工作流"""
```

见 [agent.py#L133-L148](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agent.py#L133-L148)。

**这就是「复现一个 Agent」的全部秘密**：你只要实现 `_run()`，在其中编排「调 LLM 和调工具」的顺序，就得到了一个全新工作流的 Agent。

### 7.4 基类提供的三个「瑞士军刀」

- **`_call_llm`**（[L150-L176](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agent.py#L150-L176)）：封装 `self.llm.chat(...)`，自动合并生成参数。Agent 从不直接碰底层模型。
- **`_call_tool`**（[L178-L210](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agent.py#L178-L210)）：按名字找工具、调用、**捕获异常并把错误信息文本化返回**（而不是抛出），保证循环不因工具报错而中断；返回值统一成字符串/多模态列表。
- **`_detect_tool`**（[L239-L259](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agent.py#L239-L259)）：默认从消息的 `function_call` 字段判断「是否要调工具」。子类可重写它来支持其它协议（ReAct、TIR 就都重写了它）。

### 7.5 BasicAgent —— 最小 Agent

```python
class BasicAgent(Agent):
    def _run(self, messages, lang='en', **kwargs):
        return self._call_llm(messages, extra_generate_cfg={'lang': lang})
```

见 [agent.py#L263-L269](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agent.py#L263-L269)。它就是「纯 LLM，不带任何工具和工作流」，是理解全部 Agent 的起点。

---

## 8. Function Calling 适配层（最关键的一环）

不同的模型对「工具调用」的表达方式不同：有的有原生 `tool_calls` 字段，有的只能靠纯文本 `<tool_call>...</tool_call>`。Qwen-Agent 用一个**适配层**抹平了差异，位置在 [llm/function_calling.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/function_calling.py)。

### 8.1 BaseFnCallModel

```python
class BaseFnCallModel(BaseChatModel, ABC):
    def __init__(self, cfg=None):
        super().__init__(cfg)
        fncall_prompt_type = self.generate_cfg.get('fncall_prompt_type', 'nous')  # 'nous' 或 'qwen'
        self.fncall_prompt = ...   # 选择 prompt 适配器
```

见 [function_calling.py#L23-L66](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/function_calling.py#L23-L66)。它覆盖了父类的两个钩子：

- **`_preprocess_messages`**（[L41-L66](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/function_calling.py#L41-L66)）：调用前，把「友好的 Message」翻译成模型能懂的格式。
- **`_postprocess_messages`**（[L68-L82](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/function_calling.py#L68-L82)）：调用后，把模型输出解析回带 `function_call` 的标准 Message。

### 8.2 文本模式：NousFnCallPrompt

对于没有原生 function calling 的模型，框架把「工具调用」表达成一段文本协议。核心模板见 [nous_fncall_prompt.py#L254-L266](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/fncall_prompts/nous_fncall_prompt.py#L254-L266)：

```
# Tools
You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{这里填入每个工具的 JSON schema}
</tools>

For each function call, return a json object within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
```

- **`preprocess_fncall_messages`**（[L29-L101](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/fncall_prompts/nous_fncall_prompt.py#L29-L101)）：
  - 把历史里的 `function_call` 消息「降级」成普通文本 `<tool_call>{...}</tool_call>`；
  - 把 `function` 结果消息包成 `<tool_response>...</tool_response>`；
  - 把工具 schema 拼成上面的 system 前缀。
- **`postprocess_fncall_messages`**（[L103-L251](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/fncall_prompts/nous_fncall_prompt.py#L103-L251)）：反向操作——扫描模型输出里的 `<tool_call>`，解析成 `FunctionCall`，并**在流式（不完整）输出时也能优雅降级**（[L165-L190](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/fncall_prompts/nous_fncall_prompt.py#L165-L190)）。
- 还包含 `<think>...</think>` 思维链与工具调用的分离逻辑（[L136-L146](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/fncall_prompts/nous_fncall_prompt.py#L136-L146)）。

> 除了 `nous`，还有 `qwen` 适配器（[qwen_fncall_prompt.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/fncall_prompts/qwen_fncall_prompt.py)），它会在初始化时自动追加 `FN_STOP_WORDS` 作为停止词。选择哪个由 `generate_cfg['fncall_prompt_type']` 决定。

### 8.3 原生模式 vs 文本模式

- 走 **DashScope 原生 / OpenAI 兼容**：模型直接返回 `tool_calls`，由 `_conv_qwen_agent_messages_to_oai` 与厂商实现负责转换。
- 走 **文本协议**：由 `*FnCallPrompt` 负责 pre/post 处理。

两条路径最终都把结果统一成 **带 `function_call` 的标准 Message**，所以上层的 `_detect_tool` 完全不用关心走的是哪条路。

---

## 9. Agent 家族与工作流

理解框架的方法是看每个 Agent 的 `_run()` 循环长什么样。

### 9.1 FnCallAgent —— 通用 function calling 循环

[agents/fncall_agent.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/fncall_agent.py)，核心 `_run`（[L73-L108](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/fncall_agent.py#L73-L108)）：

```python
while True:
    # 1) 调 LLM（带上所有工具的 function schema）
    for output in self._call_llm(messages, functions=[f.function for f in self.function_map.values()]):
        yield response + output                      # 流式吐给用户
    # 2) 检查模型是否要调工具
    used_any_tool = False
    for out in output:
        use_tool, tool_name, tool_args, _ = self._detect_tool(out)
        if use_tool:
            tool_result = self._call_tool(tool_name, tool_args, messages=messages, **kwargs)
            fn_msg = Message(role=FUNCTION, name=tool_name, content=tool_result,
                             extra={'function_id': out.extra.get('function_id', '1')})
            messages.append(fn_msg)                  # 工具结果作为新消息加入
            response.append(fn_msg)
            yield response
            used_any_tool = True
    # 3) 本轮没有工具调用 → 结束
    if not used_any_tool:
        break
```

要点：

- 循环上限是 `MAX_LLM_CALL_PER_RUN`（默认 20，见 [settings.py#L24](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/settings.py#L24)）——防止死循环。
- 它**继承了 Memory**：初始化时若没有 `mem` 就自动建一个（[L56-L71](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/fncall_agent.py#L56-L71)）；`_call_tool`（[L110-L121](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/fncall_agent.py#L110-L121)）会在工具需要文件时把消息里的文件传进去。
- `function_id` 用于对齐「哪次工具调用对应哪个结果」，支持并行调用。

### 9.2 Assistant —— RAG + Function Calling

[agents/assistant.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/assistant.py)，它是生产环境最常用的 Agent。`_run` 只在父类基础上**多了一步 RAG**（[L100-L114](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/assistant.py#L100-L114)）：

```python
def _run(self, messages, lang='en', knowledge='', **kwargs):
    new_messages = self._prepend_knowledge_prompt(messages, lang=lang, knowledge=knowledge, **kwargs)
    return super()._run(messages=new_messages, lang=lang, **kwargs)
```

`_prepend_knowledge_prompt`（[L116-L149](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/assistant.py#L116-L149)）做的事：

1. 若没显式给 `knowledge`，就调用 `self.mem.run(...)` 让 **Memory** 从文件里检索相关片段；
2. 把检索结果格式化成「知识库」文本（`KNOWLEDGE_TEMPLATE`，[L27-L49](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/assistant.py#L27-L49)）；
3. 拼进 system message。

> **关键洞察**：Memory 本身也是一个 Agent（见 9.6），Assistant 通过「组合」而非「继承」复用了 RAG 能力。

### 9.3 ReActChat —— 纯文本 ReAct 循环

[agents/react_chat.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/react_chat.py)。它不依赖原生 function calling，而是用 ReAct 文本范式（`Thought/Action/Action Input/Observation`）。

- prompt 模板见 [react_chat.py#L29-L47](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/react_chat.py#L29-L47)。
- `_run`（[L73-L107](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/react_chat.py#L73-L107)）循环：调 LLM → 用 `_detect_tool` 解析文本里的 `Action/Action Input` → 执行工具 → 把 `Observation` 追加进上下文 → 继续。
- 它重写了 `_detect_tool`（[L134-L152](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/react_chat.py#L134-L152)）来解析文本，并设置了停止词 `['Observation:', 'Observation:\n']`（[L68-L71](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/react_chat.py#L68-L71)）让模型在工具结果处停下。

> 这印证了基类设计的精妙：**换一种工具调用协议 = 重写 `_detect_tool` + 改 prompt + 改循环**，其余全部复用。

### 9.4 TIRMathAgent —— 用「代码执行」做工具

[agents/tir_agent.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/tir_agent.py)。TIR = Tool-Integrated Reasoning：模型输出 Python 代码，框架执行并把结果回灌。关键点：

- `extract_program`（[L33-L53](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/tir_agent.py#L33-L53)）从 ```python ... ``` 代码块里抽代码；
- `_run`（[L76-L128](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/tir_agent.py#L76-L128)）循环调用 `PythonExecutor` 工具；
- `_detect_tool`（[L130-L137](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/tir_agent.py#L130-L137)）直接把「抽到的代码」当作工具参数。

### 9.5 其它 Agent

[agents/](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents) 目录下还有：`DocQAAgent`（长文档问答，[doc_qa/](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/doc_qa)）、写作类 Agent（[writing/](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/writing)）、`VirtualMemoryAgent`、`DialogueSimulator` 等。它们都是同一个模式：**组合 LLM 与工具，在 `_run` 里写不同的编排逻辑。**

### 9.6 Memory —— 把 RAG 封装成 Agent

[memory/memory.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/memory/memory.py)，`Memory` 继承自 `Agent`（[L32-L79](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/memory/memory.py#L32-L79)）。它的 `_run`（[L81-L144](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/memory/memory.py#L81-L144)）：

1. 从消息中收集文件（`get_rag_files`）；
2. 用 `rag_keygen_strategy` 生成检索关键词（可选，会再调用一个小 LLM）；
3. 调用 `retrieval` 工具（[tools/retrieval.py#L41-L107](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/tools/retrieval.py#L41-L107)）做 **解析 + 混合检索**；
4. 把检索结果作为一条 `assistant`（name=`memory`）消息 yield 出去。

RAG 内部：`Retrieval` 先用 `DocParser` 把文件切块，再用 `HybridSearch`（关键词 + 向量 + front page）检索。

---

## 10. 多智能体：Hub / Router / GroupChat

多智能体不是新的一套东西，而是「**把 Agent 当成可被别的 Agent 编排的组件**」。

### 10.1 MultiAgentHub —— 约束而非实现

[multi_agent_hub.py#L22-L50](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/multi_agent_hub.py#L22-L50) 只提供校验：任何多智能体类必须有 `_agents: List[Agent]`，且每个 Agent 的 `name` 非空且唯一。它本身不含编排逻辑。

### 10.2 Router —— 让「主 Agent」决定找谁帮忙

[agents/router.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/router.py) 同时继承 `Assistant` 和 `MultiAgentHub`（[L36](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/router.py#L36)）。工作方式：

- 在 system prompt 里列出所有帮手（[L26-L33](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/router.py#L26-L33)）；
- `_run`（[L61-L90](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/router.py#L61-L90)）先让自身 LLM 回答；若输出里有 `Call: xxx`，就把请求转给对应子 Agent 执行，并用子 Agent 的结果覆盖。

### 10.3 GroupChat —— 群聊编排

[agents/group_chat.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/group_chat.py)，`GroupChat(Agent, MultiAgentHub)`（[L29](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/group_chat.py#L29)）。

核心是 `_select_agent`（[L168-L212](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/group_chat.py#L168-L212)），支持 4 种发言顺序：

| 方式 | 说明 |
| --- | --- |
| `auto` | 用一个宿主 Agent 读上下文选下一个发言人（默认） |
| `round_robin` | 轮流发言 |
| `random` | 随机 |
| `manual` | 手动输入 |

- `auto` 模式由 [GroupChatAutoRouter](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/group_chat_auto_router.py#L25-L95) 负责选择，它的 prompt 要求「只返回角色名或 `[STOP]`」。
- `_manage_messages`（[L214-L263](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/group_chat.py#L214-L263)）是精华：把「群里其他人的发言历史」压缩重组成「当前 Agent 视角」的对话（`角色名: 内容`），并追加 `当前角色名:` 引导它发言。
- 真人参与：`UserAgent`（[user_agent.py#L23-L26](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/user_agent.py#L23-L26)）被选中时不生成内容，而是返回 `PENDING_USER_INPUT` 占位，把控制权交还给真实用户（[group_chat.py#L147-L149](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/group_chat.py#L147-L149)）。
- 也支持用配置 dict 从角色描述自动创建多个 Assistant（[L265-L308](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/group_chat.py#L265-L308)）。

---

## 11. 一次完整调用的时序（数据如何在各层流动）

以最常见的 `Assistant + code_interpreter`（[examples/assistant_qwen3.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/examples/assistant_qwen3.py)）为例，用户问「帮我算一下并画图」：

```
用户代码: bot.run(messages=[{'role':'user','content':'...'}])
   │
   ▼
Agent.run()                         ── 归一化消息、注入 system_message
   │
   ▼
FnCallAgent._run()  ┌──────────────────────────────────────────────┐
   │                │  循环体：                                       │
   ├─► _call_llm() ─┼─► BaseChatModel.chat()                        │
   │                │      ├─ 截断/合并参数/判语言                    │
   │                │      ├─ _preprocess_messages()                │
   │                │      │    └─ BaseFnCallModel: 把工具 schema    │
   │                │      │       拼成 prompt 或传给原生 API        │
   │                │      ├─ 调模型服务（带重试）                    │
   │                │      └─ _postprocess_messages()                │
   │                │           └─ 解析出 FunctionCall               │
   │                │                                              │
   ├───────────────◄─ yield 流式回复给用户                          │
   │                                                              │
   ├─► _detect_tool() 发现要调 code_interpreter                     │
   ├─► _call_tool()  ─► CodeInterpreter.call()  执行代码            │
   │        └─ 结果封装成 role='function' 的 Message 追加进 messages│
   │                │                                              │
   └─► 再次 _call_llm()（此时上下文里已有工具结果）                   │
          └─► 模型基于结果给出最终答复 → 无工具调用 → break          │
                                                                └───┘
   │
   ▼
逐次 yield List[Message]  →  前端 typewriter_print 逐步渲染
```

可以看到，**所有复杂度都被 `chat()` 和 `_run()` 两层模板方法吸收**，各层之间只通过 `List[Message]` 通信。

---

## 12. 从零复现一个 Agent 框架

基于上面的分析，复刻思路可以拆成 6 步。**每一步都对应原框架的一个文件**，照着抄即可。

### 步骤 1：定义消息协议（对应 `llm/schema.py`）

```python
from pydantic import BaseModel
from typing import Optional, List, Union

class FunctionCall(BaseModel):
    name: str
    arguments: str          # JSON 字符串

class Message(BaseModel):
    role: str               # system / user / assistant / function
    content: Union[str, list] = ''
    name: Optional[str] = None
    function_call: Optional[FunctionCall] = None
    extra: Optional[dict] = None
```

> 目标：所有模块都吃 `Message`。

### 步骤 2：抽象 LLM（对应 `llm/base.py`）

```python
LLM_REGISTRY = {}

def register_llm(model_type):
    def deco(cls):
        LLM_REGISTRY[model_type] = cls
        return cls
    return deco

class BaseChatModel(ABC):
    def __init__(self, cfg): self.model, self.cfg = cfg.get('model'), cfg

    # 对外唯一入口：模板方法，集中处理公共逻辑
    def chat(self, messages, functions=None, stream=True, **kw):
        messages = [m if isinstance(m, Message) else Message(**m) for m in messages]
        messages = self._preprocess_messages(messages, functions)
        out = self._chat(messages, functions, stream)   # 子类实现
        return self._postprocess_messages(out)

    @abstractmethod
    def _chat(self, messages, functions, stream): ...   # 厂商实现
    def _preprocess_messages(self, messages, functions): return messages
    def _postprocess_messages(self, out): return out
```

> 目标：把「截断、重试、stop 词、类型转换」都塞进 `chat()`，子类只实现 `_chat()`。

### 步骤 3：抽象工具（对应 `tools/base.py`）

```python
TOOL_REGISTRY = {}

def register_tool(name):
    def deco(cls):
        cls.name = name
        TOOL_REGISTRY[name] = cls
        return cls
    return deco

class BaseTool(ABC):
    name = ''; description = ''; parameters = {}
    @abstractmethod
    def call(self, params, **kwargs): ...
    @property
    def function(self):
        return {'name': self.name, 'description': self.description, 'parameters': self.parameters}
    def _verify(self, params):
        import json; return params if isinstance(params, dict) else json.loads(params)
```

### 步骤 4：抽象 Agent（对应 `agent.py`）

```python
class Agent(ABC):
    def __init__(self, function_list=None, llm=None, system_message='', name=None):
        self.llm = get_chat_model(llm) if isinstance(llm, dict) else llm
        self.function_map = {}
        for t in (function_list or []):
            name = t if isinstance(t, str) else t['name']
            self.function_map[name] = TOOL_REGISTRY[name](t if isinstance(t, dict) else None)
        self.system_message, self.name = system_message, name

    # 统一入口
    def run(self, messages, **kw):
        messages = [m if isinstance(m, Message) else Message(**m) for m in messages]
        if self.system_message and (not messages or messages[0].role != 'system'):
            messages.insert(0, Message(role='system', content=self.system_message))
        yield from self._run(messages, **kw)

    @abstractmethod
    def _run(self, messages, **kw): ...            # 子类定义工作流

    def _call_llm(self, messages, functions=None, **kw):
        return self.llm.chat(messages, functions=functions, **kw)

    def _call_tool(self, name, args, **kw):
        try:    return str(self.function_map[name].call(args, **kw))
        except Exception as e:  return f'Tool error: {e}'     # 不抛出，转为文本

    def _detect_tool(self, message):
        fc = message.function_call
        return (fc is not None, fc.name if fc else None, fc.arguments if fc else None, message.content or '')
```

> 目标：`run()` 是模板方法，`_run()` 是子类唯一要写的。

### 步骤 5：写出 function calling 循环（对应 `fncall_agent.py`）

```python
class FnCallAgent(Agent):
    def _run(self, messages, **kw):
        response = []
        for _ in range(10):                       # 防止死循环
            output = []
            for output in self._call_llm(messages, functions=[f.function for f in self.function_map.values()]):
                yield response + output           # 流式
            response.extend(output); messages.extend(output)
            used = False
            for out in output:
                call, name, args, _ = self._detect_tool(out)
                if call:
                    result = self._call_tool(name, args)
                    fn_msg = Message(role='function', name=name, content=result)
                    messages.append(fn_msg); response.append(fn_msg); yield response
                    used = True
            if not used: break
        yield response
```

到这里，你已经有了一个可用的、支持工具调用的 Agent。

### 步骤 6（可选）：多智能体（对应 `multi_agent_hub.py` + `group_chat.py`）

```python
class MultiAgentHub(ABC):
    @property
    def agents(self):       # 校验 name 唯一非空
        assert all(a.name for a in self._agents)
        return self._agents

class GroupChat(Agent, MultiAgentHub):
    def __init__(self, agents, selection='round_robin'):
        self._agents = agents; self.selection = selection
    def _run(self, messages, **kw):
        for _ in range(3):                       # max_round
            agent = self._select_agent(messages)  # auto/round_robin/random/manual
            for rsp in agent.run(self._manage_messages(messages, agent.name), **kw):
                yield rsp
            messages.extend(rsp)
```

### 最小可运行示例（串起所有步骤）

```python
llm = get_chat_model({'model': 'qwen-plus', 'model_type': 'qwen_dashscope'})
bot = FnCallAgent(llm=llm, function_list=['code_interpreter'], name='demo')
for rsp in bot.run([{'role': 'user', 'content': '计算 123*456 并解释结果'}]):
    print(rsp[-1].content)
```

对照原框架可运行的完整例子：[examples/assistant_qwen3.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/examples/assistant_qwen3.py)、[examples/function_calling.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/examples/function_calling.py)。

---

## 13. 扩展点与设计小结

### 13.1 三张「注册表」支撑整个可插拔体系

| 注册表 | 位置 | 装饰器 | 新增什么时用 |
| --- | --- | --- | --- |
| `LLM_REGISTRY` | [base.py#L32](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/base.py#L32) | `@register_llm` | 接入新模型/新厂商 |
| `TOOL_REGISTRY` | [tools/base.py#L24](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/tools/base.py#L24) | `@register_tool` | 新增工具 |
| `_agents` | [multi_agent_hub.py#L22](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/multi_agent_hub.py#L22) | 继承约定 | 新增多智能体容器 |

### 13.2 两条「模板方法」贯穿始终

- **LLM 层**：`chat()`（[base.py#L118](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/base.py#L118)）固定骨架，`_chat_*` 由厂商填。
- **Agent 层**：`run()`（[agent.py#L78](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agent.py#L78)）固定骨架，`_run()` 由工作流填。

### 13.3 「工具调用即消息」是循环成立的关键

模型要调工具 → 生成 `function_call` 消息；工具结果 → `function` 消息。于是无论 ReAct、TIR 还是原生 function calling，**循环都退化成「不断往 messages 里追加消息」**，这正是 [FnCallAgent._run](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/fncall_agent.py#L73-L108) 如此简洁的原因。

### 13.4 常见扩展点速查

| 想做的事 | 改哪里 |
| --- | --- |
| 接入新模型 | 写 `BaseChatModel` 子类 + `@register_llm` |
| 新增工具 | 写 `BaseTool` 子类 + `@register_tool` |
| 新的工具调用协议 | 重写 Agent 的 `_detect_tool` + 改 prompt + 改循环 |
| 新的编排方式 | 继承 `Agent`，实现 `_run` |
| 新的多智能体调度 | 继承 `Agent, MultiAgentHub` |
| 调整 token 截断/重试 | 改 [llm/base.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/base.py) 的对应函数 |
| 全局默认值 | 改 [settings.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/settings.py) |

### 13.5 一句话总结复现心法

> **把一个 Agent 拆成「数据结构 + LLM 抽象 + 工具抽象 + 一个 `_run` 循环」；用注册表让组件可插拔；用模板方法把公共逻辑上收；用统一的 Message 协议串起一切。** 剩下所有 Agent（RAG、ReAct、TIR、群聊）都只是在这个骨架上替换 `_run` 的编排方式而已。
