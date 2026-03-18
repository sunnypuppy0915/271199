import streamlit as st
from models import get_qwen_llm
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.messages import HumanMessage  # 多模态消息需用这个类
import base64
import io
from PIL import Image

# 初始化千问多模态模型
llm = get_qwen_llm()

# 页面配置  
st.set_page_config(
    page_title="MLLM-Based",
    page_icon=":robot:",
    layout="wide"
)

# 居中标题
st.html('<h1 style="text-align: center;font-size:50px">LUMU99 多模态ChatBot</h1>')
st.html('<p style="text-align: center;font-size:30px">Author Raindog</p>')
st.divider()

# 初始化聊天历史
if "history" not in st.session_state:
    st.session_state.history = []

# 侧边栏清空按钮
if st.sidebar.button("清空聊天记录"):
    st.session_state.history.clear()
    st.rerun()  # 刷新页面

# 图片上传组件（核心新增：支持上传图片）
uploaded_file = st.sidebar.file_uploader(
    "上传图片（支持jpg/png）",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=False
)

# 辅助函数：将图片转为base64（千问多模态接口要求）
def image_to_base64(image):
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

# 渲染历史消息（修正：message.type → message.role）
for message in st.session_state.history:
    with st.chat_message(name=message.type):
        # 如果是图片消息，额外渲染图片
        if hasattr(message, "image_url") and message.image_url:
            st.image(message.image_url["url"], width=400)
        st.markdown(message.content)

# 1. 处理图片+文字输入（核心新增）
query = st.chat_input("输入问题（可结合上传的图片提问）")
if query and uploaded_file:
    # 读取上传的图片
    image = Image.open(uploaded_file)
    # 转为base64编码
    image_base64 = image_to_base64(image)
    
    # 显示用户消息（文字+图片）
    with st.chat_message(name="human"):
        st.image(image, width=400)  # 显示图片
        st.markdown(query)          # 显示文字
    
    # 构造多模态消息（千问要求的格式）
    human_msg = HumanMessage(
        content=[
            {"type": "text", "text": query},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}}
        ]
    )
    st.session_state.history.append(human_msg)
    
    # 调用千问多模态模型生成回答（流式输出）
    with st.chat_message(name="ai"):
        response = llm.stream(input=st.session_state.history)
        with st.empty():
            temp = ""
            for chunk in response:
                temp += chunk.content
                st.markdown(temp)
            st.session_state.history.append(AIMessage(content=temp))

# 2. 处理纯文字输入（保留原有逻辑）
elif query and not uploaded_file:
    with st.chat_message(name="human"):
        st.markdown(query)
        st.session_state.history.append(HumanMessage(content=query))
    
    with st.chat_message(name="ai"):
        response = llm.stream(input=st.session_state.history)
        with st.empty():
            temp = ""
            for chunk in response:
                temp += chunk.content
                st.markdown(temp)
            st.session_state.history.append(AIMessage(content=temp))

# 限制聊天记录长度（最多10条）
if len(st.session_state.history) > 10:
    st.session_state.history = st.session_state.history[-10:]