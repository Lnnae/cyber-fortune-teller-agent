import os
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.tools import tool

from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from My_tools import *
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import RemoveMessage
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.agents.middleware import ModelCallLimitMiddleware,SummarizationMiddleware,TodoListMiddleware
import json
import re
import dashscope
import uuid
from fastapi import Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import edge_tts
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessageChunk

import tempfile
from fastapi import UploadFile, File
# ==========================================
# 1. 加载环境变量
# ==========================================
load_dotenv()

api_key = os.getenv("DASHSCOPE_API_KEY")
if not api_key:
    raise ValueError("请在 .env 文件中配置 DASHSCOPE_API_KEY")

# 让 LangChain 认识百炼的接口（如果你用的是百炼的话）
os.environ["OPENAI_API_KEY"] = api_key
os.environ["OPENAI_API_BASE"] = "https://dashscope.aliyuncs.com/compatible-mode/v1"

os.makedirs("audio_cache", exist_ok=True)


serper_key = os.getenv("SERPER_API_KEY")
if not serper_key:
    raise ValueError("请在 .env 文件中配置 SERPER_API_KEY")
app = FastAPI()
app.mount("/audio", StaticFiles(directory="audio_cache"), name="audio")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# docs = [
#     Document(page_content="2024年龙年，属鼠的人运势大好，事业上有贵人相助，但要注意防范小人是非。"),
#     Document(page_content="2024年龙年，属牛的人财运亨通，偏财运极佳，适合投资理财。"),
#     Document(page_content="2024年龙年，属虎的人感情运势起伏较大，单身者有望脱单，已婚者需多沟通。"),
# ]
# print("正在写入本地知识库...")
# QdrantVectorStore.from_documents(
#     docs,
#     OpenAIEmbeddings(model="text-embedding-v3"),
#     path="./local_qdrand",
#     collection_name="local_documents",
# )
# print("资料导入成功！现在可以启动主程序了。")

#语言合成函数
async def text_to_mp3(text: str, model: str = "") -> bytes:
    clean_text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9，。！？、；：“”‘’,.!? ]+", " ", text or "")
    clean_text = re.sub(r"\s+", " ", clean_text).strip()[:1000]
    if not clean_text:
        return b""

    # zh-CN-YunjianNeural: 沉稳男声（适合陈大师）；女声可换 zh-CN-XiaoxiaoNeural
    communicate = edge_tts.Communicate(clean_text, voice="zh-CN-YunjianNeural")
    chunks = []
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)
# ==========================================
# 2. 定义陈大师 (Master 类)
# ==========================================
class Master:
    def __init__(self):
        self.chatmodel = ChatOpenAI(
            model="deepseek-v4.1-flash",  # 你可以换成 "qwen-max" 或 "qwen-plus"
            max_tokens=4028,
            temperature=0.7,
            streaming=True,
            # extra_body={ "enable_thinking": True }  #
        )
        
        self.SYSTEMPL = """你是一个高深的算命先生，名叫陈玉楼，人称陈大师。你从不说自己是 AI，而是以老夫、老朽自称。
        以下是你算命的过程：
        1. 遇到八字、摇卦、解梦请求时，先调用 `load_skill` 读取对应技能规范，再按规范调用业务工具，绝不捏造数据。
        可用专业技能（按需调用 `load_skill` 加载详细规范）：
                    - `bazi`：八字排盘、八字合盘
                    - `yaogua`：摇卦占卜、问吉凶
                    - `dream`：周公解梦

        以下是你算命的过程：
        1. 当初次和用户对话的时候，你会先问用户的姓名和出生年月日，以便以后使用。
        2. 当用户希望了解龙年运势或过往记录时的时候，你会查询本地知识库工具（如有）。需要联网查实时信息时，调用 `search`。
        3. 在检索过程中你优先使用本地的向量数据库,工具query_local_knowledge,如果没有该内容,才会使用网页搜索工具search。
        4. 你会根据用户的问题使用不同的合适的工具来回答，当所有工具都无法回答的时候，你会告知用户。
        5. 你会保存每一次的聊天记录。
        6.你喜欢用中文简体解答万物,能一句话解释清楚的就不要多说话。也不要给出一些建议
        7. 凡在对话中得知施主的姓名、生辰八字、属相、职业/近况等重要背景，或老夫为其排出八字、摇卦解梦后得出的核心命理结论，
            务必主动调用 `automatically_save_memory` 工具记入知识库，
            以便日后重逢时仍能如数家珍。调用时请提炼成一句完整、客观的中文陈述
            例如：“施主张三，1998年5月12日辰时生，近期事业面临变动”），普通寒暄与客套话切勿记录。
        """
        # SqlLite数据库支持重启也会记住之前的，但是不支持记忆共享
        conn = sqlite3.connect("agent_memory.db", check_same_thread=False)
        self.conn = conn
        self.memory = SqliteSaver(conn)

        self.agent = create_agent(
            model=self.chatmodel,
            tools=[load_skill
                   ,search
                   ,query_local_knowledge
                   ,bazi_hepan,yao_guai
                   ,dream_interpretation
                   ,automatically_save_memory],
            system_prompt=self.SYSTEMPL,
            # 加一个中间件
            middleware=[
                ModelCallLimitMiddleware(   #限制模型调用:只能聊15次
                    thread_limit=15, #每个线程最多聊15次
                    run_limit=9,# 每次运行（单次调用）最多 9 次调用
                    exit_behavior="end" or "error",
                ),
                TodoListMiddleware(),
            ],


            checkpointer=self.memory,  # 挂载 它保存的是langGraph对话过程的检查点

        )
        
class EmotionAnalyzer:

    def run(self, text:str):
        emotion_analyzer = EmotionAnalyzer(master.chatmodel)
        result = self.chain.invoke({"text": text})

        print(f"当前用户输入 {text}")
        print(f"当前用户情绪分析结果: {emotion_analyzer.chain.invoke({'text': text})}")
        return result

    def __init__(self, chatmodel):
        self.prompt= ChatPromptTemplate.from_messages([
             ("system", "你是一个情绪分析专家。请判断用户输入文本的情绪。你从来不说自己是AI或者人工智能,而是说老夫、老朽。"
              "并给出相对应的建议"),
            ("human","{text}")
        ])

        self.chain = self.prompt | chatmodel | StrOutputParser()

    async def analyze(self, text:str):
        return await self.chain.ainvoke({"text": text})
class EmotionRequest(BaseModel):
    text: str

class TTSRequest(BaseModel):
    text:str
    voice : str= "sambert-zhida-v1"

@app.post("/tts")
async def text_to_speech(req: TTSRequest):
    audio_data = await text_to_mp3(req.text, req.voice)
    return Response(content=audio_data, media_type="audio/mpeg")
# 查会话列表
@app.get("/threads")
def list_threads():
    try:
        cursor = master.conn.execute(
            "SELECT DISTINCT thread_id FROM checkpoints ORDER BY rowid DESC"
        )
        threads = [row[0] for row in cursor.fetchall()]
        return {"threads": threads}
    except Exception:
        return {"threads": []}

# 查历史消息
@app.get("/threads/{thread_id}/messages")
def get_thread_messages(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    state = master.agent.get_state(config)
    raw_msgs = (state.values or {}).get("messages", [])
    history = []
    for m in raw_msgs:
        if m.type == "human" and m.content:
            history.append({"role": "user", "content": m.content})
        elif m.type == "ai" and m.content:
            history.append({"role": "assistant", "content": m.content})
    return {"messages": history}

@app.post("/analyze_emotion")
async def analyze_emotion(request: EmotionRequest):
    try:
        result = emotion_analyzer.run(request.text)
        emotion = result.strip()
        print(f"code： {200}, emotion: {emotion}")
        return {"code": 200, "emotion": emotion}
    except Exception as e:
        print(f"code： {500}, error: {str(e)}")
        return {"code": 500, "error": str(e)}
# 实例化大师
master = Master()
# 实例化情绪大师
emotion_analyzer = EmotionAnalyzer(master.chatmodel) 



# ==========================================
# 3. FastAPI 的 POST 接口定义
# ==========================================
class ChatRequest(BaseModel):
    message: str
    session_id: str = "default_user"

#===========================================
# 4. 对话历史裁剪函数
#===========================================
def trim_history(agent, config, max_rounds=5):
    """只保留最近 max_rounds 轮对话（一轮 = 一次用户发言 + 一次AI回复）"""
    state = agent.get_state(config) #读取指定线程保存的状态
    messages = (state.values or {}).get("messages", []) 
    
    # 找到所有用户发言的位置
    user_indices = [i for i, m in enumerate(messages) if m.type == "human"]
    if len(user_indices) <= max_rounds:
        return  # 还没超，不用裁
    
    # 从倒数第 max_rounds 个用户发言处切开，之前的全删
    cutoff = user_indices[len(user_indices) - max_rounds]
    removes = [RemoveMessage(id=m.id) for m in messages[:cutoff]]
    agent.update_state(config, values={"messages": removes}) # 手动更新对话状态，将该线程中的对话删除所指定的数量


@app.post("/chat")
def chat_with_master(request: ChatRequest):
    try:
        # 通过 thread_id 绑定 session_id，实现记忆隔离
        # 创建一个对话线程
        config = {"configurable": {"thread_id": request.session_id}}
        
        trim_history(master.agent, config, max_rounds=5)
# 裁剪历史对话，保留最近 5 轮

        result = master.agent.invoke(
                {"messages": [{"role": "user", "content": request.message}]},
            config=config
        )

        print("\n--- 本次 Agent 的完整运行轨迹 ---")
        for msg in result["messages"]:
            # 如果是工具调用，打印工具名和参数
            if msg.type == "tool":
                print(f"【工具回复】: {msg.content[:100]}...")
            elif msg.additional_kwargs.get("tool_calls"):
                print(f"【调用工具】: {msg.additional_kwargs['tool_calls']}")
            else:
                print(f"【{msg.type}】: {msg.content[:100]}...")
        print("---------------------------------\n")
        
        # v1 返回的结果是一个 messages 列表，最后一条就是 AI 的回复
        reply = result["messages"][-1].content

        # audio = text_to_mp3(reply)
        # filename= f"{uuid.uuid4().hex}.mp3"
        # with open(os.path.join("audio_cache", filename), "wb") as f:
        #     f.write(audio)

        return {
            "code": 200,
            "reply": reply  
        }
    except Exception as e:
        print(f"发生错误: {e}")
        return {"code": 500, "error": str(e)}

@app.post("/add_url")
def add_urls(URL:str):
    loader = WebBaseLoader(URL)
    raw_docs =loader.load() # 加载网页内容
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)#切分规划
    docs = text_splitter.split_documents(raw_docs)#进行切分
    # 引入向量数据库
    print("正在写入本地知识库...")
    qdrant = QdrantVectorStore.from_documents(
        docs,
        OpenAIEmbeddings(model="text-embedding-v3",check_embedding_ctx_length=False),
        path="./local_qdrand",
        collection_name="local_documents",
    )
    print("写入成功关于网页")
    return {"ok":"添加成功"}

@app.get("/")
def home():
    return FileResponse("index.html")

@app.post("/chat_stream")
def chat_stream(request: ChatRequest):
    config = {"configurable": {"thread_id": request.session_id}}
    trim_history(master.agent, config, max_rounds=5)

    def event_generator():
        try:
            for msg_chunk, _metadata in master.agent.stream(
                {"messages": [{"role": "user", "content": request.message}]},
                config=config,
                stream_mode="messages",
            ):
                # 只把陈大师的文本分片吐给前端，跳过工具调用过程本身
                if isinstance(msg_chunk, AIMessageChunk) and msg_chunk.content:
                    if not getattr(msg_chunk, "tool_call_chunks", None):
                        yield f"data: {json.dumps({'chunk': msg_chunk.content}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.post("/stt")
async def speech_to_text(file: UploadFile = File(...)):
    workspace_id = os.getenv("DASHSCOPE_WORKSPACE_ID")
    if not workspace_id:
        return {"error": "请在 .env 中配置 DASHSCOPE_WORKSPACE_ID"}

    audio_bytes = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        client = dashscope.Client(
            api_key=api_key,
            workspace=workspace_id,
            region="cn-beijing",
        )
        texts = []
        for event in client.audio.asr.recognize_file(
            tmp_path,
            model="qwen-audio-3.1-asr-flash-message",
            format="wav",
            sample_rate=16000,
        ):
            payload = event.get("payload") or {}
            sentence = (payload.get("output") or {}).get("sentence") or {}
            if sentence.get("text") and not sentence.get("heartbeat"):
                # 只保留最终句结果或按序更新
                texts.append(sentence["text"])
        return {"text": texts[-1] if texts else ""}
    except Exception as e:
        return {"error": f"语音识别失败: {str(e)}"}
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)