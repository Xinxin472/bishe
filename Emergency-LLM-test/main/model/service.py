# from .test_search import Agent
from .RAG import Agent

# 全局单例Agent实例，在模块加载时就初始化
print("正在初始化Agent实例（包括BM25索引）...")
_agent_instance = Agent()
print("Agent实例初始化完成！")

def _get_agent():
    """获取Agent单例实例"""
    global _agent_instance
    return _agent_instance

# 将本函数替换为模型的入口函数
def answer(message, history, mode='normal'):
    """
    回答用户问题

    Args:
        message: 用户消息
        history: 历史对话
        mode: 模式选择 'case'(情景分析) 或 'normal'(智能问答)
    """
    agent = _get_agent()
    return agent.query(message, history, mode)
