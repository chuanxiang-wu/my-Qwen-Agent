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