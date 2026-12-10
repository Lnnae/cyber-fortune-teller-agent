import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document

# 加载百炼的 Key
load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("DASHSCOPE_API_KEY")
os.environ["OPENAI_API_BASE"] = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# 准备资料
docs = [
    Document(page_content="2024年龙年，属鼠的人运势大好，事业上有贵人相助，但要注意防范小人是非。"),
    Document(page_content="2024年龙年，属牛的人财运亨通，偏财运极佳，适合投资理财。"),
    Document(page_content="2024年龙年，属虎的人感情运势起伏较大，单身者有望脱单，已婚者需多沟通。"),
]

print("正在连接 Qdrant 并生成向量，请稍等...")

# 核心：建库并写入数据
QdrantVectorStore.from_documents(
    docs,
    OpenAIEmbeddings(model="text-embedding-v3",check_embedding_ctx_length=False),
    path="./local_qdrand",           # 使用相对路径
    collection_name="local_documents", # 必须叫这个名字
)

print("✅ 本地知识库建库成功！现在你可以去运行 main.py 了。")