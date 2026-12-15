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