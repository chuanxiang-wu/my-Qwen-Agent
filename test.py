from mini_qwen_agent.llm import get_chat_model
from mini_qwen_agent.agent import BasicAgent

base_url = 'https://api.deepseek.com'
model_name = 'deepseek-flash'
api_key = ''


llm_config = {
    'model': model_name,
    'api_base': base_url,
    'api_key': api_key,
}
llm = get_chat_model(llm_config)


# chat() 默认 stream=True，返回生成器（不能下标）；stream=False 直接拿到 List[Message]
# chunk = llm.chat([{'role': 'user', 'content': '你好，请问你是谁'}], stream=False)
# print(chunk[-1].content)


# Agent.run() 也是生成器（yield from），用 list() 收集后再取最后一项
# bot = BasicAgent(llm=llm_config, system_message='你是GPT6.3-Astra')
# response = list(bot.run([{'role': 'user', 'content': '你好，请问你是谁'}]))[-1][-1].content
# print(response)


out = llm.chat(
    [{'role': 'user', 'content': '帮我用 add 工具计算 1 加 2'}],
    functions=[{
        'name': 'add',
        'description': '计算两个数之和',
        'parameters': {
            'type': 'object',
            'properties': {'a': {'type': 'number'}, 'b': {'type': 'number'}},
            'required': ['a', 'b'],
        },
    }],
    stream=False,
)
print(out[-1].content)
print(out[-1].function_call)   # name='add'
