from mini_qwen_agent.llm import get_chat_model

base_url = 'https://api.deepseek.com'
model_name = 'deepseek-flash'
api_key = ''

llm = get_chat_model({
    'model': model_name,
    'api_base': base_url,
    'api_key': api_key,
    'generate_cfg': {'delta_stream': True},
})

# 直接输出增量内容（打字机效果）
for chunk in llm.chat([{'role': 'user', 'content': '你好，请问你是谁'}]):
    print(chunk[-1].content, end='', flush=True)
print()
