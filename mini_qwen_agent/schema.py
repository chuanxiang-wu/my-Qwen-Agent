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