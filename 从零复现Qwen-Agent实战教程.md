# 从零复现 Qwen-Agent 实战教程

> 配套阅读：[Qwen-Agent架构与实现详解.md](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/Qwen-Agent架构与实现详解.md)（先看架构，再看本教程动手写）。
>
> 本教程目标：**从一个空目录开始，一步步写出一个能跑通「LLM 调用 + 工具调用 + RAG + ReAct + 多智能体」的迷你框架 `mini_qwen_agent`**。每写一个文件，都会先讲「实现什么功能」，再讲「为什么这样设计」，最后给「可运行代码 + 验证方法」。
>
> 全程可离线运行：我们内置一个「假模型」`FakeChatModel`，无需任何 API Key 就能验证每一步。

---

## 目录

- [0. 准备：环境与目录规划](#0-准备环境与目录规划)
- [阶段一：消息协议（先定“通用语言”）](#阶段一消息协议先定通用语言)
- [阶段二：LLM 抽象层 + 假模型](#阶段二llm-抽象层--假模型)
- [阶段三：工具（Tool）抽象层](#阶段三工具tool抽象层)
- [阶段四：Agent 基类](#阶段四agent-基类)
- [阶段五：Function Calling 适配层（文本协议）](#阶段五function-calling-适配层文本协议)
- [阶段六：FnCallAgent —— 工具调用循环](#阶段六fncallagent--工具调用循环)
- [阶段七：Memory —— 把 RAG 封装成 Agent](#阶段七memory--把-rag-封装成-agent)
- [阶段八：Assistant —— RAG + 工具](#阶段八assistant--rag--工具)
- [阶段九：ReActChat —— 换一种工具调用协议](#阶段九reactchat--换一种工具调用协议)
- [阶段十：多智能体（Hub / Router / GroupChat）](#阶段十多智能体hub--router--groupchat)
- [阶段十一：接入真实模型、流式渲染与 GUI](#阶段十一接入真实模型流式渲染与-gui)
- [12. 复盘：这套设计为什么好](#12-复盘这套设计为什么好)

---

## 0. 准备：环境与目录规划

### 功能目标

搭好一个可导入的 Python 包骨架。

### 为什么要先规划目录

Qwen-Agent 的目录结构本身就体现分层思想。我们把同样的分层在迷你项目里复刻出来，后面每加一个文件都在「对的位置」：

```
mini_qwen_agent/
├── __init__.py            # 暴露 Agent、MultiAgentHub
├── schema.py              # 第0层：消息协议
├── settings.py            # 全局默认值
├── llm/
│   ├── __init__.py        # 工厂 get_chat_model + 注册表
│   ├── base.py            # LLM 抽象 + 注册机制
│   ├── fake.py            # 假模型（离线测试用）
│   └── function_calling.py# 函数调用适配
├── tools/
│   ├── __init__.py        # 工具注册表导出
│   └── base.py            # 工具抽象 + 注册机制
├── agents/
│   ├── __init__.py
│   ├── fncall_agent.py
│   ├── assistant.py
│   ├── react_chat.py
│   ├── memory.py
│   └── group_chat.py
├── agent.py               # Agent 基类
└── multi_agent_hub.py     # 多智能体约束
```

### 环境

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install pydantic
```

> 对照真实项目：目录见 [qwen_agent/](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent)。

### 设计原因

- **分层 = 依赖单向**：上层（agents）依赖下层（llm、tools、schema），下层永远不反向依赖上层。这让任意一层可单独替换。
- **按职责分包**：`llm/`、`tools/`、`agents/` 各自独立，团队协作时边界清晰。

---

## 阶段一：消息协议（先定“通用语言”）

### 功能目标

定义框架内部所有人对话用的统一数据结构：`Message` / `ContentItem` / `FunctionCall`。

### 为什么第一步就写它

这是整个框架的地基。回到心法：`Agent = LLM + Tools + 循环`。这三者要协作，就必须讲同一种「语言」。如果 LLM 层返回一种结构、Tool 层接收另一种结构，上层就得写一堆转换代码。

**统一成 `Message` 之后**，一个巨大的简化出现了：**「调用工具」不再是一个特殊动作，而是「往消息列表里追加一条消息」**——模型要调工具 → 追加一条带 `function_call` 的 assistant 消息；工具结果 → 追加一条 `role="function"` 的消息。循环逻辑因此退化成「不断 append」。

Qwen-Agent 正是这么做的，见 [llm/schema.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/schema.py)。

### 代码：`mini_qwen_agent/schema.py`

```python
from typing import List, Optional, Union
from pydantic import BaseModel

# 角色常量
SYSTEM, USER, ASSISTANT, FUNCTION = 'system', 'user', 'assistant', 'function'

class FunctionCall(BaseModel):
    """模型要求调用某个工具。arguments 是 JSON 字符串（还没解析）。"""
    name: str
    arguments: str

class ContentItem(BaseModel):
    """多模态内容单元：一次只装一种。"""
    text: Optional[str] = None
    image: Optional[str] = None
    file: Optional[str] = None

class Message(BaseModel):
    """对话的最小单位，全框架统一使用。"""
    role: str
    content: Union[str, List[ContentItem]] = ''
    name: Optional[str] = None                       # 哪个 agent / 工具
    function_call: Optional[FunctionCall] = None     # 它要求调用的工具
    reasoning_content: Optional[str] = None          # 思维链（可选）
    extra: Optional[dict] = None                     # 附加信息（如 function_id）

    # 让消息既能 msg.role，也能 msg['role']，兼容两种写法
    def __getitem__(self, k):
        return getattr(self, k)
```

### 对照与验证

```python
from mini_qwen_agent.schema import Message, FunctionCall
m = Message(role='assistant', function_call=FunctionCall(name='add', arguments='{"a":1,"b":2}'))
print(m.function_call.name)   # add
print(m['role'])              # assistant
```

### 设计原因

- **用 pydantic 而非裸 dict**：获得类型校验（role 只能是 4 种之一）和自动序列化能力。真实项目还额外做了 dict 兼容，见 [schema.py#L37-L66](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/schema.py#L37-L66)。
- **`function_call.arguments` 存字符串**：因为它是「模型原始输出」，还没经过解析校验；真正解析留给工具执行前做。
- **`extra` 字段**：用来携带 `function_id` 等框架内部信息，不污染业务语义。

---

## 阶段二：LLM 抽象层 + 假模型

### 功能目标

定义所有模型的统一接口，并用「注册表 + 工厂」让模型可插拔；再写一个假模型用于离线测试。

### 为什么需要抽象层

现实中有 DashScope、OpenAI、Azure、vLLM 等不同后端，它们的 SDK、参数、返回格式都不同。如果每次换模型都改 Agent 代码，框架就没法用。

**解法**：定义一个抽象基类 `BaseChatModel`，把所有「与厂商无关的脏活」（输入校验、token 截断、重试、stop 词、类型转换）放在父类的 `chat()` 里，子类只需实现最核心的「怎么发一次请求」。

这就是**模板方法模式**。真实项目见 [llm/base.py#L118-L290](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/base.py#L118-L290)。

### 代码：`mini_qwen_agent/llm/base.py`

```python
from abc import ABC, abstractmethod
from typing import Iterator, List, Optional, Union
from mini_qwen_agent.schema import Message

LLM_REGISTRY = {}

def register_llm(model_type):
    """装饰器：把模型类登记到注册表，实现按名字取用。"""
    def deco(cls):
        LLM_REGISTRY[model_type] = cls
        return cls
    return deco

class BaseChatModel(ABC):
    def __init__(self, cfg: Optional[dict] = None):
        cfg = cfg or {}
        self.model = cfg.get('model', '')
        self.generate_cfg = cfg.get('generate_cfg', {})

    def chat(self, messages, functions=None, stream=True, extra_generate_cfg=None):
        """对外唯一入口：模板方法。子类只实现 _chat。"""
        # 1) 统一成 List[Message]
        messages = [m if isinstance(m, Message) else Message(**m) for m in messages]
        # 2) 是否为函数调用模式
        fncall_mode = bool(functions)
        # 3) 预处理（子类可覆盖，用于把函数调用转成 prompt）
        messages = self._preprocess_messages(messages, functions)
        # 4) 真正调用模型 —— 子类实现
        output = self._chat(messages, functions, stream)
        # 5) 后处理（子类可覆盖，用于把文本解析回 FunctionCall）
        output = self._postprocess_messages(output)
        return output

    @abstractmethod
    def _chat(self, messages: List[Message], functions, stream: bool) -> Union[List[Message], Iterator[List[Message]]]:
        ...

    def _preprocess_messages(self, messages: List[Message], functions) -> List[Message]:
        return messages

    def _postprocess_messages(self, output):
        return output
```

### 代码：`mini_qwen_agent/llm/fake.py`（离线假模型）

```python
from mini_qwen_agent.llm.base import BaseChatModel, register_llm
from mini_qwen_agent.schema import Message, ASSISTANT

@register_llm('fake')
class FakeChatModel(BaseChatModel):
    """不联网的假模型：第一次被问要工具时，要求调用 add 工具；第二次给最终答案。"""

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self._step = 0

    def _chat(self, messages, functions, stream):
        self._step += 1
        if functions and self._step == 1:
            # 模拟模型决定调用工具（文本协议，见阶段五）
            text = '<tool_call>{"name": "add", "arguments": {"a": 3, "b": 4}}</tool_call>'
        else:
            text = '经过计算，答案是 7。'
        return [Message(role=ASSISTANT, content=text)]
```

### 代码：`mini_qwen_agent/llm/__init__.py`（工厂）

```python
import copy
from mini_qwen_agent.llm.base import LLM_REGISTRY, BaseChatModel
from mini_qwen_agent.llm import fake  # noqa: 导入以触发注册

def get_chat_model(cfg):
    """根据配置实例化模型；支持按 model_type 查表或从 model 推断。"""
    if isinstance(cfg, str):
        cfg = {'model': cfg, 'model_type': 'fake'}
    cfg = copy.deepcopy(cfg)
    model_type = cfg.get('model_type')
    if model_type is None:                 # 简单推断
        model_type = 'fake' if 'fake' in cfg.get('model', '') else 'fake'
    if model_type not in LLM_REGISTRY:
        raise ValueError(f'Unknown model_type: {model_type}')
    return LLM_REGISTRY[model_type](cfg)
```

> 对照真实项目工厂逻辑（含 vl/audio/http 推断）：[llm/__init__.py#L31-L100](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/__init__.py#L31-L100)。

### 验证

```python
from mini_qwen_agent.llm import get_chat_model
llm = get_chat_model({'model_type': 'fake'})
print(llm.chat([{'role': 'user', 'content': 'hi'}])[-1].content)
```

### 设计原因

- **注册表 + 工厂**：新增模型只写一个类加一行 `@register_llm`，上层零改动。这是「可插拔」的标准手法。
- **模板方法**：把跨模型的公共逻辑上收，子类保持极简（真实项目里 `QwenChatAtDS` 只实现了请求与解析，见 [qwen_dashscope.py#L29-L58](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/qwen_dashscope.py#L29-L58)）。
- **父类管脏活**：截断、重试、缓存这些和业务无关，集中在一处最好维护。

---

## 阶段三：工具（Tool）抽象层

### 功能目标

定义所有工具的接口 `BaseTool`，以及工具注册表。

### 为什么工具要标准化

LLM 看到的「工具」本质上是一段 JSON schema（名字、描述、参数）。框架需要：

1. 能列出所有可用工具的 schema 喂给模型；
2. 能按名字执行工具并统一拿到结果；
3. 能在执行前校验参数。

把这三件事固化到 `BaseTool`，任何工具只要继承它即可被框架识别。真实项目见 [tools/base.py#L109-L191](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/tools/base.py#L109-L191)。

### 代码：`mini_qwen_agent/tools/base.py`

```python
import json
from abc import ABC, abstractmethod
from typing import Optional, Union

TOOL_REGISTRY = {}

def register_tool(name):
    def deco(cls):
        cls.name = name
        TOOL_REGISTRY[name] = cls
        return cls
    return deco

class BaseTool(ABC):
    name: str = ''
    description: str = ''
    parameters: dict = {}   # JSON Schema

    def __init__(self, cfg: Optional[dict] = None):
        self.cfg = cfg or {}

    @abstractmethod
    def call(self, params: Union[str, dict], **kwargs):
        """执行工具，返回结果（字符串或结构化数据）。"""
        ...

    @property
    def function(self) -> dict:
        """喂给模型的函数签名（兼容 OpenAI 格式）。"""
        return {'name': self.name, 'description': self.description, 'parameters': self.parameters}

    def _verify(self, params) -> dict:
        if isinstance(params, str):
            params = json.loads(params or '{}')
        return params
```

### 代码：`mini_qwen_agent/tools/__init__.py`（注册一个示例工具）

```python
from mini_qwen_agent.tools.base import BaseTool, TOOL_REGISTRY, register_tool

@register_tool('add')
class AddTool(BaseTool):
    description = '计算两个数之和'
    parameters = {
        'type': 'object',
        'properties': {'a': {'type': 'number'}, 'b': {'type': 'number'}},
        'required': ['a', 'b'],
    }
    def call(self, params, **kwargs):
        args = self._verify(params)
        return str(args['a'] + args['b'])
```

### 验证

```python
from mini_qwen_agent.tools import TOOL_REGISTRY
tool = TOOL_REGISTRY['add']()
print(tool.function)              # {'name':'add', ...}
print(tool.call('{"a":3,"b":4}')) # 7
```

### 设计原因

- **`function` 属性**：把「工具」自动暴露成「模型能懂的 schema」，无需手写映射。
- **注册表与 LLM 完全对称**：降低心智负担——记住一套机制即可。
- **`_verify` 前置校验**：模型可能生成脏参数，工具内部假定参数合法，边界校验放在入口。真实项目还用 `jsonschema` 严格校验，见 [base.py#L140-L162](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/tools/base.py#L140-L162)。

---

## 阶段四：Agent 基类

### 功能目标

定义 Agent 的统一接口：`run()`（对外模板方法） + `_run()`（子类实现的工作流）。

### 为什么 Agent 要有基类

不同 Agent（纯问答、工具调用、群聊）对外应该长得一样——都是「输入消息列表，输出消息列表流」。把公共逻辑（消息归一化、注入 system message、返回类型转换）放进基类 `run()`，各 Agent 只需实现自己的「工作流」`_run()`。

这又是**模板方法**。真实项目见 [agent.py#L31-L269](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agent.py#L31-L269)。

### 代码：`mini_qwen_agent/agent.py`

```python
from abc import ABC, abstractmethod
from typing import Iterator, List, Optional, Union

from mini_qwen_agent.llm import get_chat_model
from mini_qwen_agent.schema import Message, SYSTEM, FUNCTION
from mini_qwen_agent.tools import TOOL_REGISTRY

class Agent(ABC):
    def __init__(self, function_list=None, llm=None, system_message='', name=None, description=None):
        self.llm = get_chat_model(llm) if isinstance(llm, dict) else llm
        self.system_message = system_message
        self.name = name
        self.description = description
        self.function_map = {}
        for t in (function_list or []):
            self._init_tool(t)

    def _init_tool(self, tool):
        if isinstance(tool, str):
            name, cfg = tool, None
        else:
            name, cfg = tool['name'], tool
        if name not in TOOL_REGISTRY:
            raise ValueError(f'Tool {name} not registered.')
        self.function_map[name] = TOOL_REGISTRY[name](cfg)

    def run(self, messages, **kwargs) -> Iterator[List[Message]]:
        # 1) 归一化为 Message
        messages = [m if isinstance(m, Message) else Message(**m) for m in messages]
        # 2) 注入 system_message（同时支持用户自定义 system）
        if self.system_message and (not messages or messages[0].role != SYSTEM):
            messages.insert(0, Message(role=SYSTEM, content=self.system_message))
        # 3) 交给子类工作流
        yield from self._run(messages, **kwargs)

    @abstractmethod
    def _run(self, messages: List[Message], **kwargs) -> Iterator[List[Message]]:
        ...

    # 三把“瑞士军刀”
    def _call_llm(self, messages, functions=None, **kwargs):
        return self.llm.chat(messages=messages, functions=functions, **kwargs)

    def _call_tool(self, name, args='{}', **kwargs):
        if name not in self.function_map:
            return f'Tool {name} does not exist.'
        try:
            return str(self.function_map[name].call(args, **kwargs))
        except Exception as e:                      # 关键：不抛出，转为文本
            return f'An error occurred when calling tool `{name}`: {e}'

    def _detect_tool(self, message: Message):
        fc = message.function_call
        return (fc is not None,
                fc.name if fc else None,
                fc.arguments if fc else None,
                message.content or '')

class BasicAgent(Agent):
    """最小 Agent：纯 LLM。"""
    def _run(self, messages, **kwargs):
        return self._call_llm(messages, **kwargs)
```

### 验证

```python
from mini_qwen_agent.agent import BasicAgent
from mini_qwen_agent.llm import get_chat_model
bot = BasicAgent(llm={'model_type': 'fake'}, system_message='你是助手')
print(list(bot.run([{'role': 'user', 'content': 'hi'}]))[-1][-1].content)
```

### 设计原因

- **`run()` vs `_run()` 分离**：公共逻辑只写一次；每个 Agent 只关心「我这一轮怎么编排」。
- **`_call_tool` 捕获异常并文本化**：如果工具抛异常会打断整个循环；把它变成一条「工具报错」消息喂回模型，模型往往能自行纠错重试。这是健壮性的关键设计，见 [agent.py#L178-L210](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agent.py#L178-L210)。
- **`_detect_tool` 做成可覆盖**：默认读 `function_call` 字段，但子类可改写成解析文本（ReAct 就这么干）。**一个虚方法换来了多种工具协议的支持**。

---

## 阶段五：Function Calling 适配层（文本协议）

### 功能目标

让「没有原生 function calling 的模型」也能调用工具：把工具 schema 编进 prompt，再解析模型输出的文本。

### 为什么需要它

有些模型没有原生的 `tool_calls` 字段，只能靠纯文本约定。框架用一段固定文本协议：

```
<tools> ...工具的JSON schema... </tools>
要求模型用 <tool_call>{"name": ..., "arguments": {...}}</tool_call> 回复
```

- **调用前**（preprocess）：把历史里的 `function_call`/`function` 消息“降级”成普通文本；
- **调用后**（postprocess）：扫描模型输出里的 `<tool_call>`，解析回 `FunctionCall`。

这样上层完全不用管模型走的是原生还是文本协议——**输出永远是标准 `Message`**。真实项目见 [nous_fncall_prompt.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/fncall_prompts/nous_fncall_prompt.py)。

### 代码：扩展示例（把它接进 `function_calling.py`）

```python
# mini_qwen_agent/llm/function_calling.py
import json
from typing import List
from mini_qwen_agent.llm.base import BaseChatModel
from mini_qwen_agent.schema import Message, SYSTEM, USER, ASSISTANT, FUNCTION, FunctionCall

FN_CALL_TEMPLATE = """# Tools
You may call functions within <tool_call></tool_call> tags:
<tools>
{tool_descs}
</tools>
Example: <tool_call>{{"name": <name>, "arguments": <args-json>}}</tool_call>"""

class BaseFnCallModel(BaseChatModel):
    def _preprocess_messages(self, messages: List[Message], functions) -> List[Message]:
        if not functions:
            return messages
        # 1) 把历史 function_call/function 降级为文本
        new = []
        for m in messages:
            if m.function_call:
                txt = f'<tool_call>{{"name":"{m.function_call.name}","arguments":{m.function_call.arguments}}}</tool_call>'
                new.append(Message(role=ASSISTANT, content=txt))
            elif m.role == FUNCTION:
                new.append(Message(role=USER, content=f'<tool_response>{m.content}</tool_response>'))
            else:
                new.append(m)
        # 2) 把工具 schema 拼进 system
        descs = '\n'.join(json.dumps({'type': 'function', 'function': f}, ensure_ascii=False) for f in functions)
        tool_sys = FN_CALL_TEMPLATE.format(tool_descs=descs)
        if new and new[0].role == SYSTEM:
            new[0].content = (new[0].content or '') + '\n\n' + tool_sys
        else:
            new = [Message(role=SYSTEM, content=tool_sys)] + new
        return new

    def _postprocess_messages(self, output):
        # 从模型输出里抽出 <tool_call> 解析成 FunctionCall
        new = []
        for m in output:
            text = m.content or ''
            if '<tool_call>' in text:
                raw = text.split('<tool_call>', 1)[1].split('</tool_call>', 1)[0].strip()
                try:
                    obj = json.loads(raw)
                    new.append(Message(role=ASSISTANT,
                                       function_call=FunctionCall(name=obj['name'],
                                                                  arguments=json.dumps(obj['arguments']))))
                    continue
                except Exception:
                    pass
            new.append(m)
        return new
```

然后让假模型继承它：

```python
# mini_qwen_agent/llm/fake.py
from mini_qwen_agent.llm.function_calling import BaseFnCallModel
from mini_qwen_agent.llm.base import register_llm

@register_llm('fake')
class FakeChatModel(BaseFnCallModel):
    ...  # _chat 同前
```

### 验证

```python
llm = get_chat_model({'model_type': 'fake'})
out = list(llm.chat([{'role': 'user', 'content': 'x'}],
                    functions=[{'name': 'add', 'description': '', 'parameters': {}}]))
print(out[-1].function_call)   # name='add'
```

### 设计原因

- **适配层的价值**：把「模型能力差异」隔离在一个类里，Agent 层对此零感知。
- **preprocess/postprocess 成对出现**：调用前降级、调用后升级，保证历史消息始终能被「再次」送入模型而不出错。
- **流式容错**：真实项目在两处做了处理——`<tool_call>` 可能被拆成半个（[nous_fncall_prompt.py#L165-L190](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/fncall_prompts/nous_fncall_prompt.py#L165-L190)），以及 `<think>` 思维链与工具调用的分离（[L136-L146](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/fncall_prompts/nous_fncall_prompt.py#L136-L146)）。

---

## 阶段六：FnCallAgent —— 工具调用循环

### 功能目标

实现「问模型 → 若要求调工具就执行 → 结果喂回 → 再问」的核心循环。这是整个框架最常被复用的工作流。

### 为什么循环长这样

因为「工具调用即消息」——只要不断把工具结果作为 `function` 消息 append 进 `messages`，下一轮模型自然能看到结果并决定「继续调工具」还是「给最终答案」。循环的终止条件是**本轮没有任何工具调用**。真实项目见 [fncall_agent.py#L73-L108](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/fncall_agent.py#L73-L108)。

### 代码：`mini_qwen_agent/agents/fncall_agent.py`

```python
from typing import Iterator, List
from mini_qwen_agent.agent import Agent
from mini_qwen_agent.schema import Message, FUNCTION

MAX_LLM_CALL_PER_RUN = 10   # 防止死循环

class FnCallAgent(Agent):
    def _run(self, messages: List[Message], **kwargs) -> Iterator[List[Message]]:
        response = []
        for _ in range(MAX_LLM_CALL_PER_RUN):
            # 1) 调模型（带上所有工具 schema）
            output = []
            for output in self._call_llm(
                    messages,
                    functions=[f.function for f in self.function_map.values()]):
                yield response + output              # 流式吐给用户
            if not output:
                break
            response.extend(output)
            messages.extend(output)

            # 2) 检查是否需要调工具
            used_tool = False
            for out in output:
                use, name, args, _ = self._detect_tool(out)
                if use:
                    result = self._call_tool(name, args, messages=messages)
                    fn_msg = Message(role=FUNCTION, name=name, content=result)
                    messages.append(fn_msg)          # 工具结果加入上下文
                    response.append(fn_msg)
                    yield response
                    used_tool = True
            # 3) 本轮没有工具调用 → 结束
            if not used_tool:
                break
        yield response
```

### 验证（离线，端到端）

```python
from mini_qwen_agent.agents.fncall_agent import FnCallAgent
from mini_qwen_agent.llm import get_chat_model

bot = FnCallAgent(llm={'model_type': 'fake'},
                  function_list=['add'],
                  system_message='你是会算数的助手')
for rsp in bot.run([{'role': 'user', 'content': '3+4 等于几?'}]):
    last = rsp[-1]
print('最终回复:', last.content)
```

预期：模型先产出 tool_call → 框架执行 add 得到 7 → 再问模型 → 返回「答案是 7」。

### 设计原因

- **循环上限 `MAX_LLM_CALL_PER_RUN`**：模型可能陷入「工具调用死循环」，必须兜底。
- **流式 yield**：每轮都 `yield response + output`，前端可以边生成边显示（体验关键）。
- **`function_id`**：真实项目里一条消息可同时要求并行调用多个工具，用 `function_id` 把「哪个调用」和「哪个结果」配对，见 [fncall_agent.py#L98-L105](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/fncall_agent.py#L98-L105)。

---

## 阶段七：Memory —— 把 RAG 封装成 Agent

### 功能目标

把一个「从文件里检索相关内容」的能力实现出来，并**把它本身做成一个 Agent**。

### 为什么 RAG 也做成 Agent

RAG 的输入是「消息 + 文件」，输出是「检索到的知识文本」——这和 Agent 的接口完全一致（进消息、出消息）。既然接口一致，就用同一个抽象：**Memory 就是一个特殊 Agent**。于是 Assistant 可以像调用任何子模块一样调用它，实现**组合而非继承**。

真实项目见 [memory/memory.py#L32-L154](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/memory/memory.py#L32-L154)。

### 代码：`mini_qwen_agent/agents/memory.py`（简化版 RAG）

```python
from typing import Iterator, List
from mini_qwen_agent.agent import Agent
from mini_qwen_agent.schema import Message, ASSISTANT

class Memory(Agent):
    """极简 RAG：把文件内容按关键词出现与否做粗略筛选后返回。"""

    def _run(self, messages: List[Message], files: List[str] = None, **kwargs) -> Iterator[List[Message]]:
        files = files or []
        if not files:
            yield [Message(role=ASSISTANT, content='', name='memory')]
            return
        # 取最后一条用户消息作为查询词
        query = messages[-1].content if messages else ''
        snippets = []
        for path in files:
            try:
                with open(path, encoding='utf-8') as fh:
                    text = fh.read()
            except Exception:
                continue
            for kw in str(query).split():
                if kw in text:
                    idx = text.find(kw)
                    snippets.append(text[max(0, idx - 50): idx + 200])
                    break
        # 把检索结果作为一条 assistant 消息返回
        yield [Message(role=ASSISTANT, content='\n\n'.join(snippets) or '', name='memory')]
```

### 验证

```python
import os
os.makedirs('tmp', exist_ok=True)
open('tmp/kb.txt', 'w', encoding='utf-8').write('Python 是一种编程语言。水在 100 度沸腾。')
mem = Memory(llm={'model_type': 'fake'})
rsp = list(mem.run([{'role': 'user', 'content': 'Python'}], files=['tmp/kb.txt']))
print(rsp[-1][-1].content)
```

### 设计原因

- **RAG = Agent**：接口统一带来的优雅——任何需要「先检索再回答」的 Agent 都能组合 Memory。
- **关键词生成可插拔**：真实项目先用一个小 LLM（keygen strategy）把用户问题转成关键词再检索，见 [memory.py#L107-L132](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/memory/memory.py#L107-L132)；是否启用由 `rag_keygen_strategy` 配置决定。
- **检索工具独立**：真正的检索（解析 PDF、分块、混检）被封装成 `retrieval` 工具，见 [tools/retrieval.py#L41-L107](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/tools/retrieval.py#L41-L107)。Memory 只负责「组织流程」。

---

## 阶段八：Assistant —— RAG + 工具

### 功能目标

生产环境最常用的 Agent：先检索知识，再走工具调用循环。

### 为什么用「继承 + 一小步」

Assistant 继承了 FnCallAgent 的整个工具循环，只在 `_run` 前面**多插一步**：把 Memory 检索到的知识拼进 system message。于是「RAG + 工具调用」两个能力被无缝叠加，而不是重新写一遍。真实项目见 [assistant.py#L81-L149](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/assistant.py#L81-L149)。

### 代码：`mini_qwen_agent/agents/assistant.py`

```python
from typing import Iterator, List
from mini_qwen_agent.agents.fncall_agent import FnCallAgent
from mini_qwen_agent.agents.memory import Memory
from mini_qwen_agent.schema import Message, SYSTEM

KNOWLEDGE_TEMPLATE = """# 知识库
{knowledge}"""

class Assistant(FnCallAgent):
    def __init__(self, *args, files=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.mem = Memory(llm=self.llm, files=files)

    def _run(self, messages: List[Message], lang='zh', **kwargs) -> Iterator[List[Message]]:
        messages = self._prepend_knowledge(messages, **kwargs)
        return super()._run(messages, lang=lang, **kwargs)

    def _prepend_knowledge(self, messages, **kwargs):
        # 1) 让 Memory 检索
        *_, last = self.mem.run(messages, files=self.mem.system_files if hasattr(self.mem, 'system_files') else [], **kwargs)
        knowledge = last[-1].content
        if not knowledge:
            return messages
        # 2) 拼进 system
        prompt = KNOWLEDGE_TEMPLATE.format(knowledge=knowledge)
        if messages and messages[0].role == SYSTEM:
            messages[0].content = (messages[0].content or '') + '\n\n' + prompt
        else:
            messages = [Message(role=SYSTEM, content=prompt)] + messages
        return messages
```

### 验证

```python
from mini_qwen_agent.agents.assistant import Assistant
bot = Assistant(llm={'model_type': 'fake'}, function_list=['add'], system_message='助手')
rsp = list(bot.run([{'role': 'user', 'content': '3+4?'}]))
print(rsp[-1][-1].content)
```

### 设计原因

- **能力叠加靠组合**：`FnCallAgent`（工具）+ `Memory`（RAG）= `Assistant`，两个能力像积木一样组合。
- **知识注入点统一**：无论知识来自文件还是外部字符串，都走 `_prepend_knowledge`，再统一拼进 system，逻辑集中。

---

## 阶段九：ReActChat —— 换一种工具调用协议

### 功能目标

实现 ReAct（Reason + Act）文本范式，验证「换工具协议只需重写 `_detect_tool`」这一设计的威力。

### 为什么它几乎不用改别的地方

ReAct 不依赖原生 function calling，而是约定模型输出：

```
Thought: 我需要查一下
Action: add
Action Input: {"a": 3, "b": 4}
Observation: 7      ← 工具结果由框架填回
```

**对比 FnCallAgent 的差异只有两点**：用了不同的 prompt，以及 `_detect_tool` 从「读 function_call 字段」变成「解析文本」。其余（调 LLM、执行工具、循环）完全复用。真实项目见 [react_chat.py#L50-L152](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/react_chat.py#L50-L152)。

### 代码：`mini_qwen_agent/agents/react_chat.py`

```python
import json
from typing import Iterator, List, Tuple
from mini_qwen_agent.agents.fncall_agent import FnCallAgent
from mini_qwen_agent.schema import Message, ASSISTANT

PROMPT_REACT = """你有以下工具:
{tool_descs}

按此格式作答:
Thought: 思考
Action: 工具名(从 [{tool_names}] 选)
Action Input: 参数
Observation: 工具结果
... (可重复)
Final Answer: 最终答案

Question: {query}
Thought:"""

class ReActChat(FnCallAgent):
    def _run(self, messages: List[Message], **kwargs) -> Iterator[List[Message]]:
        text_messages = self._prepend_react_prompt(messages)
        response = 'Thought: '
        for _ in range(10):
            output = []
            for output in self._call_llm(text_messages):
                yield [Message(role=ASSISTANT, content=response + (output[-1].content or ''))]
            if not output:
                break
            response += output[-1].content or ''
            has_action, action, action_input, thought = self._detect_tool(output[-1].content or '')
            if not has_action:
                break
            obs = self._call_tool(action, action_input, messages=messages)
            observation = f'\nObservation: {obs}\nThought: '
            response += observation
            yield [Message(role=ASSISTANT, content=response)]
            text_messages[-1].content += \
                thought + f'\nAction: {action}\nAction Input: {action_input}' + observation

    def _prepend_react_prompt(self, messages):
        tool_descs = '\n'.join(f"- {t.name}: {t.description}" for t in self.function_map.values())
        tool_names = ','.join(self.function_map.keys())
        q = messages[-1].content
        return messages[:-1] + [Message(role='user',
                                        content=PROMPT_REACT.format(tool_descs=tool_descs,
                                                                    tool_names=tool_names, query=q))]

    def _detect_tool(self, text: str) -> Tuple[bool, str, str, str]:
        if '\nAction:' in '\n' + text and 'Action Input:' in text:
            i = ('\n' + text).rfind('\nAction:')
            j = text.rfind('Action Input:')
            action = ('\n' + text)[i + len('\nAction:'):].split('\n')[0].strip()
            action_input = text[j + len('Action Input:'):].strip()
            thought = text[:i if i > 0 else 0]
            return True, action, action_input, thought
        return False, None, None, text
```

### 验证

把假模型改成「第一步输出 Action，第二步输出 Final Answer」即可跑通。**重点体会：我们只新增了一个文件，没有动 LLM 层、工具层、Agent 基类一行代码。**

### 设计原因

- **`_detect_tool` 是「协议适配点」**：把它做成可覆盖的虚方法，就一次性支持了 function-calling 与 ReAct 两种协议，将来加新协议（如 TIR 的代码块）也只需再重写一次。
- **停止词控制**：真实项目给 ReAct 设了 `stop=['Observation:', ...]`，让模型在工具结果处自然停下（[react_chat.py#L68-L71](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/react_chat.py#L68-L71)）。

---

## 阶段十：多智能体（Hub / Router / GroupChat）

### 功能目标

让多个 Agent 协作：一个「路由器」把任务分派给合适的专家；或一群 Agent 按顺序发言。

### 为什么用 Mixin + 约束

- **`MultiAgentHub` 只做约束不做事**：它规定「多智能体类必须有唯一命名的 `_agents` 列表」。把约束抽出来，任何类都能 `class X(Agent, MultiAgentHub)` 获得「具备多智能体资格」。
- **Router = Assistant + MultiAgentHub**：它本质是个会「决定找谁帮忙」的 Assistant，因此直接继承 Assistant 再叠加 Hub 能力。
- **GroupChat**：核心是「选谁发言」+「把群聊历史重组成本角色的视角」。

真实项目见 [multi_agent_hub.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/multi_agent_hub.py)、[router.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/router.py)、[group_chat.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/group_chat.py)。

### 代码：`mini_qwen_agent/multi_agent_hub.py`

```python
from abc import ABC
from typing import List
from mini_qwen_agent.agent import Agent

class MultiAgentHub(ABC):
    @property
    def agents(self) -> List[Agent]:
        assert isinstance(self._agents, list) and self._agents
        assert all(a.name for a in self._agents), '所有 agent 必须有名字'
        assert len({a.name for a in self._agents}) == len(self._agents), '名字必须唯一'
        return self._agents

    @property
    def agent_names(self):
        return [a.name for a in self.agents]
```

### 代码：`mini_qwen_agent/agents/group_chat.py`

```python
import copy
from typing import Iterator, List
from mini_qwen_agent.agent import Agent
from mini_qwen_agent.multi_agent_hub import MultiAgentHub
from mini_qwen_agent.schema import Message

class GroupChat(Agent, MultiAgentHub):
    def __init__(self, agents, selection='round_robin', **kwargs):
        super().__init__(**kwargs)
        self._agents = agents
        self.selection = selection

    def _run(self, messages, max_round=3, **kwargs) -> Iterator[List[Message]]:
        messages = copy.deepcopy(messages)
        response = []
        for _ in range(max_round):
            agent = self._select_agent(messages)
            new_messages = self._manage_messages(messages, agent.name)
            for rsp in agent.run(new_messages, **kwargs):
                yield response + rsp
            if not rsp:
                break
            response += rsp
            messages.extend(rsp)
        yield response

    def _select_agent(self, messages):
        if self.selection == 'round_robin':
            names = self.agent_names
            try:
                idx = names.index(messages[-1].name)
            except (ValueError, IndexError):
                idx = -1
            return self.agents[(idx + 1) % len(self.agents)]
        return self.agents[0]   # 简化：其它策略略

    def _manage_messages(self, messages, name):
        """把群聊历史重组成「当前角色视角」：别人的话作为 user 背景，我接着说话。"""
        history = []
        for m in messages:
            if m.role == 'system' or not m.content:
                continue
            history.append(f'{m.name or m.role}: {m.content}')
        history.append(f'{name}: ')
        return [Message(role='user', content='\n'.join(history))]
```

### 验证

```python
from mini_qwen_agent.agents.assistant import Assistant
from mini_qwen_agent.agents.group_chat import GroupChat

a = Assistant(llm={'model_type': 'fake'}, name='小明', description='', system_message='你是小明')
b = Assistant(llm={'model_type': 'fake'}, name='小红', description='', system_message='你是小红')
chat = GroupChat(agents=[a, b], selection='round_robin', llm={'model_type': 'fake'})
print(list(chat.run([{'role': 'user', 'content': '聊聊数学'}]))[-1][-1].name)
```

### 设计原因

- **约束与实现分离**：`MultiAgentHub` 保证「多智能体系统合法」，具体调度策略（round_robin / random / auto / manual）留在子类，见 [group_chat.py#L168-L212](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/group_chat.py#L168-L212)。
- **视角重组是群聊的关键难点**：每个 Agent 只能看到「别人说的话 + 我该接话」，`_manage_messages` 负责这个转换（[group_chat.py#L214-L263](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/group_chat.py#L214-L263)）。
- **真人参与**：真实项目用 `UserAgent` 返回占位符把控制权交还用户，见 [user_agent.py#L23-L26](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/user_agent.py#L23-L26)。

---

## 阶段十一：接入真实模型、流式渲染与 GUI

### 功能目标

把假模型换成真实模型，并把流式输出接到界面。

### 1) 接入真实模型（照抄结构）

写一个继承 `BaseFnCallModel` 的类，实现 `_chat`：

```python
# mini_qwen_agent/llm/qwen.py
import dashscope
from mini_qwen_agent.llm.function_calling import BaseFnCallModel
from mini_qwen_agent.llm.base import register_llm
from mini_qwen_agent.schema import Message, ASSISTANT

@register_llm('qwen_dashscope')
class QwenChatAtDS(BaseFnCallModel):
    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.model = self.model or 'qwen-max'

    def _chat(self, messages, functions, stream):
        msgs = [m.model_dump() for m in messages]
        resp = dashscope.Generation.call(self.model, messages=msgs,
                                         result_format='message', stream=False,
                                         **self.generate_cfg)
        return [Message(role=ASSISTANT, content=resp.output.choices[0].message.content)]
```

> 对照真实实现（含流式累积、OAI 格式转换、错误处理）：[qwen_dashscope.py#L29-L120](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/qwen_dashscope.py#L29-L120)。

### 2) 流式渲染

因为 `Agent.run()` 返回的是「消息快照生成器」，前端可以这样逐字渲染：

```python
from mini_qwen_agent.agents.assistant import Assistant

bot = Assistant(llm={'model_type': 'qwen_dashscope', 'model': 'qwen-max'},
                function_list=['add'],
                system_message='你是助手')
messages = [{'role': 'user', 'content': '计算 3+4'}]
shown = ''
for rsp in bot.run(messages):
    text = rsp[-1].content or ''
    print(text[len(shown):], end='', flush=True)   # 只打印新增部分 → 打字机效果
    shown = text
```

### 3) GUI

真实项目基于 Gradio 封装了 `WebUI`。最小可用版：

```python
import gradio as gr
from mini_qwen_agent.agents.assistant import Assistant

bot = Assistant(llm={'model_type': 'qwen_dashscope'}, system_message='助手')

def chat(query, history):
    messages = [{'role': 'user', 'content': query}]
    final = ''
    for rsp in bot.run(messages):
        final = rsp[-1].content
    return final

gr.ChatInterface(chat).launch()
```

> 真实项目 GUI 见 [gui/web_ui.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/gui/web_ui.py)，可运行示例见 [examples/assistant_qwen3.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/examples/assistant_qwen3.py)。

### 4) 配置化默认值

把 token 上限、循环次数、工作目录等抽到 `settings.py`，便于统一调整。真实项目见 [settings.py#L19-L39](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/settings.py#L19-L39)。

### 设计原因

- **流式快照 vs delta**：框架默认每个 yield 给「完整快照」，前端自己做差量显示。好处是重试、后处理、stop 词逻辑都更简单（真实项目 `_full_stream_output` 正是如此，[qwen_dashscope.py#L109-L120](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/qwen_dashscope.py#L109-L120)）。
- **模型与 UI 解耦**：UI 只消费 `run()` 的消息流，换模型/换 Agent 都不影响 UI。

---

## 12. 复盘：这套设计为什么好

按「设计决策 → 原因 → 对应源码」总结，方便你迁移到自己的项目：

| 设计决策 | 为什么这么做 | 源码 |
| --- | --- | --- |
| 统一 `Message` 协议 | 让 LLM/Tool/Agent 用同一种语言沟通，消除转换代码 | [schema.py](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/schema.py) |
| 「工具调用即消息」 | 把调用动作归一成「append 消息」，循环逻辑极简化 | [agent.py#L239-L259](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agent.py#L239-L259) |
| 注册表 + 工厂（LLM/Tool） | 可插拔：新增实现不改上层 | [llm/base.py#L32](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/base.py#L32)、[tools/base.py#L24](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/tools/base.py#L24) |
| 模板方法 `chat()` | 公共脏活（截断/重试/缓存）上收，子类极简 | [llm/base.py#L118](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/base.py#L118) |
| 模板方法 `run()` | 对外接口统一，工作流留给 `_run` | [agent.py#L78](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agent.py#L78) |
| 可覆盖的 `_detect_tool` | 一个虚方法支持多种工具协议（fncall/ReAct/TIR） | [react_chat.py#L134-L152](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agents/react_chat.py#L134-L152) |
| 工具异常文本化返回 | 循环不被打断，模型可自纠错 | [agent.py#L191-L203](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/agent.py#L191-L203) |
| RAG 做成 Agent | 接口一致 → 组合而非继承 | [memory.py#L32](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/memory/memory.py#L32) |
| 多智能体用 Mixin + 约束 | 约束复用，策略可插拔 | [multi_agent_hub.py#L22](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/multi_agent_hub.py#L22) |
| 流式「完整快照」 | 简化重试与后处理，前端做差量 | [qwen_dashscope.py#L109](file:///c:/Users/Wuchuanxiang/Desktop/github_project/Qwen-Agent/qwen_agent/llm/qwen_dashscope.py#L109) |

### 一句话总结复现心法

> **先定通用语言（Message），再抽象三大件（LLM / Tool / Agent），用注册表让它们可插拔，用模板方法把公共逻辑上收，用可覆盖的钩子（`_detect_tool`）兼容不同协议。** 剩下的所有 Agent——RAG、ReAct、TIR、群聊——都只是在这个骨架上替换 `_run` 的编排方式而已。
