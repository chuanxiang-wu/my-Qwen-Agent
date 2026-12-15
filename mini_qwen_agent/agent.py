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