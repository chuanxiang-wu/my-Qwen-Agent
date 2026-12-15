import copy
import os
from typing import Iterator, List, Optional

import openai

from mini_qwen_agent.llm.base import LLM_REGISTRY, BaseChatModel, register_llm
from mini_qwen_agent.schema import ASSISTANT, FUNCTION, FunctionCall, Message


@register_llm('oai')
class TextChatAtOAI(BaseChatModel):
    """通过 OpenAI 兼容接口调用大模型，支持流式输出与函数调用（tools 接口）。"""

    def __init__(self, cfg: Optional[dict] = None):
        super().__init__(cfg)
        cfg = cfg or {}
        # 未指定模型时给个默认值
        self.model = self.model or 'deepseek-flash'

        # 兼容 api_base / base_url / model_server 三种字段名
        api_base = cfg.get('api_base') or cfg.get('base_url') or cfg.get('model_server')
        api_base = (api_base or '').strip()
        api_key = cfg.get('api_key') or os.getenv('OPENAI_API_KEY')
        api_key = (api_key or 'EMPTY').strip()

        api_kwargs = {}
        if api_base:
            api_kwargs['base_url'] = api_base
        if api_key:
            api_kwargs['api_key'] = api_key
        # 部分环境的 brotli 解码器与 httpx 版本不兼容，固定用 gzip/deflate 规避
        api_kwargs['default_headers'] = {'Accept-Encoding': 'gzip, deflate'}
        self._client = openai.OpenAI(**api_kwargs)

    def _chat(self, messages: List[Message], functions=None, stream: bool = True):
        messages = self._convert_messages(messages)
        kwargs = dict(self.generate_cfg)
        delta_stream = kwargs.pop('delta_stream', False)
        if functions:                       # 进入函数调用模式：转成 tools 格式
            kwargs['tools'] = [f if f.get('type') else {'type': 'function', 'function': f}
                               for f in functions]
            kwargs.setdefault('tool_choice', 'auto')
        if stream:
            return self._chat_stream(messages, delta_stream=delta_stream, **kwargs)
        return self._chat_no_stream(messages, **kwargs)

    def _chat_stream(self, messages: List[dict], delta_stream: bool = False, **kwargs) -> Iterator[List[Message]]:
        response = self._client.chat.completions.create(
            model=self.model, messages=messages, stream=True, **kwargs)
        content, reasoning = '', ''
        tool_calls = {}                     # index -> {'id', 'name', 'arguments'}
        for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            d_reasoning = getattr(delta, 'reasoning_content', None)
            d_content = delta.content
            d_tool_calls = getattr(delta, 'tool_calls', None) or []
            if not (d_reasoning or d_content or d_tool_calls):
                continue                    # 跳过只有 finish_reason 的空块

            if delta_stream:                # 直接产出这一小段增量（打字机效果）
                res = []
                if d_reasoning:
                    res.append(Message(role=ASSISTANT, content='', reasoning_content=d_reasoning))
                if d_content:
                    res.append(Message(role=ASSISTANT, content=d_content))
                for tc in d_tool_calls:
                    fn = getattr(tc, 'function', None)
                    res.append(Message(role=ASSISTANT, content='', extra={'function_id': tc.id},
                                       function_call=FunctionCall(name=(fn.name or '') if fn else '',
                                                                  arguments=(fn.arguments or '') if fn else '')))
                if res:
                    yield res
                continue

            reasoning += d_reasoning or ''
            content += d_content or ''
            for tc in d_tool_calls:         # 按 index 累积工具调用
                idx = getattr(tc, 'index', 0) or 0
                cur = tool_calls.setdefault(idx, {'id': '', 'name': '', 'arguments': ''})
                if tc.id:
                    cur['id'] = tc.id
                fn = getattr(tc, 'function', None)
                if fn:
                    cur['name'] += fn.name or ''
                    cur['arguments'] += fn.arguments or ''

            res = []                        # 每次产出「当前完整结果」
            if reasoning:
                res.append(Message(role=ASSISTANT, content='', reasoning_content=reasoning))
            if content:
                res.append(Message(role=ASSISTANT, content=content))
            for cur in tool_calls.values():
                res.append(Message(role=ASSISTANT, content='',
                                   function_call=FunctionCall(name=cur['name'], arguments=cur['arguments']),
                                   extra={'function_id': cur['id']}))
            yield res

    def _chat_no_stream(self, messages: List[dict], **kwargs) -> List[Message]:
        response = self._client.chat.completions.create(
            model=self.model, messages=messages, stream=False, **kwargs)
        message = response.choices[0].message
        if getattr(message, 'tool_calls', None):
            return [Message(role=ASSISTANT, content='',
                            function_call=FunctionCall(name=tc.function.name, arguments=tc.function.arguments),
                            extra={'function_id': tc.id})
                    for tc in message.tool_calls]
        if getattr(message, 'function_call', None):     # 兼容旧的 function_call 字段
            return [Message(role=ASSISTANT, content='', function_call=FunctionCall(
                name=message.function_call.name, arguments=message.function_call.arguments))]
        return [Message(role=ASSISTANT, content=message.content or '')]

    def _convert_messages(self, messages: List[Message]) -> List[dict]:
        """把框架内的 Message 转成 OpenAI 接口需要的 dict。"""
        result = []
        for msg in messages:
            content = msg.content if isinstance(msg.content, str) \
                else [self._convert_content_item(c) for c in msg.content]
            extra = msg.extra or {}
            if msg.role == FUNCTION:        # 工具执行结果 → role=tool
                result.append({'role': 'tool',
                               'tool_call_id': extra.get('function_id') or msg.name or '',
                               'content': content})
                continue
            item = {'role': msg.role, 'content': content}
            if msg.name:
                item['name'] = msg.name
            if msg.function_call:           # 助手要求调用工具 → tool_calls
                item['tool_calls'] = [{
                    'id': extra.get('function_id') or msg.function_call.name,
                    'type': 'function',
                    'function': {'name': msg.function_call.name,
                                 'arguments': msg.function_call.arguments},
                }]
            result.append(item)
        return result

    @staticmethod
    def _convert_content_item(item) -> dict:
        if item.text is not None:
            return {'type': 'text', 'text': item.text}
        if item.image is not None:
            return {'type': 'image_url', 'image_url': {'url': item.image}}
        raise ValueError(f'Unsupported content item: {item}')


def get_chat_model(cfg):
    """根据配置实例化模型；支持按 model_type 查表，默认走 OpenAI 接口。"""
    if isinstance(cfg, str):
        cfg = {'model': cfg}
    cfg = copy.deepcopy(cfg)
    model_type = cfg.get('model_type', 'oai')
    if model_type not in LLM_REGISTRY:
        raise ValueError(f'Unknown model_type: {model_type}')
    return LLM_REGISTRY[model_type](cfg)
