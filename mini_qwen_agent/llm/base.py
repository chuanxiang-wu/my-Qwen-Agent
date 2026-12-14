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