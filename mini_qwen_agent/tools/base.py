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