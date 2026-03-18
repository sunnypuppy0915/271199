# 注意：新版 LangChain 中 ChatOpenAI 从 langchain_openai 导入（不是 langchain.chat_models）
from langchain_openai import ChatOpenAI
#from langchain_community.embeddings import DashScopeEmbeddings

DASHSCOPE_API_KEY="sk-6594de94de284112a93ac32b705af030"

def get_qwen_llm():
    # 1. 替换成你自己的阿里云通义千问 API Key（必须改！否则无法调用）
    api_key = "sk-6594de94de284112a93ac32b705af030"
    
    # 2. 通义千问的兼容 OpenAI 接口地址（固定）
    base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    
    # 3. 模型名称（qwen3-max 是千问3.0旗舰版，也可以用 qwen-turbo 免费版）
    model = "qwen-vl-plus"
    
    # 4. 创建并返回 LLM 实例
    llm = ChatOpenAI(
        base_url=base_url,
        api_key=api_key,
        model=model,
    )
    return llm

def get_qwen_embed():
    embed=DashScopeEmbeddings(model="text-embedding-v1")
    return embed