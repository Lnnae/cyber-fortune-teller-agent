from langgraph.checkpoint.memory import MemorySaver
from langchain_core.tools import tool
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.prompts import MessagesPlaceholder
#json引用
from langchain_core.output_parsers import JsonOutputParser
#requests引用
import requests
#json引用
import json
from langchain_core.documents import Document
from datetime import datetime
#引用BM25
import jieba
from rank_bm25 import BM25Okapi
import os
from dotenv import load_dotenv

from pathlib import Path 

import traceback
SKILLS_DIR = (Path(__file__).resolve().parent / "skills").resolve()
load_dotenv()
api_key = os.getenv("YUANFENJU_API_KEY")

# ==========================================
@tool
def load_skill(skill_name: str) -> str:
    """按需加载专业占卜技能的详细规范。
    可用技能名称（skill_name）：
    - bazi：八字排盘与合盘规范
    - yaogua：摇卦占卜规范
    - dream：周公解梦规范
    遇到上述需求时，必须先调用本工具加载规范，再执行对应业务工具。
    """
    clean_name = (skill_name or "").strip().lower()
    target_file = (SKILLS_DIR / clean_name / "SKILL.md").resolve()

    if not target_file.is_relative_to(SKILLS_DIR) or not target_file.is_file():
        available = [p.name for p in SKILLS_DIR.iterdir() if p.is_dir() and (p / "SKILL.md").is_file()]
        return f"未找到技能 '{skill_name}'。当前可用技能有：{', '.join(available)}"

    return target_file.read_text(encoding="utf-8")
# ==========================================
@tool
def search(query: str) -> str:
    """
    使用 SERPER API 进行搜索,如果你不知道实时信息或需要查询网络内容，请使用此工具
    """
    try:
        serp = GoogleSerperAPIWrapper()
        return serp.run(query)
        print(f"【工具调用】搜索结果: {result[:100]}...") 
        return result
    except Exception as e:
        return f"搜索失败: {str(e)}"

# ==========================================
# 本地库调用
@tool
def query_local_knowledge(query: str) -> str:
    
    """ 当用户希望了解关于龙年运势的时候，你必须使用 query_local_knowledge 工具查询，绝对不允许凭空捏造。
"""
    client=None
    try:
         # 连接已经建好的本地库
        client = QdrantClient(path="./local_qdrand")
        if not client.collection_exists("local_documents"):
            return "老夫查阅典籍，尚未建立本地知识库"

        embedding = OpenAIEmbeddings(
            model="text-embedding-v3",
            check_embedding_ctx_length=False,
        )
        vector_Store = QdrantVectorStore(
            client=client,
            collection_name="local_documents",
            embedding=embedding,
        )

        #语义检索
        dense_docs=vector_Store.as_retriever(
            # search_type="mmr"再做一轮数学重排（MMR 算法在做向量重排/归一化时容易除以零）挑出“既相关、互相之间又不重复”的结果
            search_type="mmr", #similarity相似度优先,所有内容算余弦相似度，谁和问题最像，就按分数从高到低直接返回前 4 条
            search_kwargs={"k":4},
        ).invoke(query)
        #稀疏检索
        # scroll将Qdrant的每条文字拿出来放到all_texts
        #   BM25 计算平均文档长度时遇到了空数据（比如库里暂无有效文本，或某些文本切词后变成了空列表 []）
        sparse_texts=[]
        try: 
            point, _=client.scroll(
                collection_name="local_documents",
                limit=1000,
                with_payload=True,
            )
            all_texts=[
                p.payload.get("page_content","")
                for p in point
                if p.payload and p.payload.get("page_content")# 判断是否存在这条内容且不为空
            ]
            # 过滤掉切词后为空的文本
            valid_pairs = [
                    (t, [w for w in jieba.lcut_for_search(t) if w.strip()])
                    for t in all_texts
                ]
            valid_pairs = [(t, tokens) for t, tokens in valid_pairs if tokens]

            query_tokens = [w for w in jieba.lcut_for_search(query) if w.strip()]
            if valid_pairs and query_tokens:
                valid_texts=[t for t, _ in valid_pairs]
                tokenized_corpus=[tokens for _, tokens in valid_pairs]
                bm25=BM25Okapi(tokenized_corpus)
                bm25_scores=bm25.get_scores(query_tokens)

                ranked_indices=sorted(
                    range(len(bm25_scores)),
                    key=lambda i : bm25_scores[i],
                    reverse=True,
                )
                sparse_texts=[
                    valid_texts[i] for i in ranked_indices[:4] if bm25_scores[i] > 0
                ]
        except Exception as bm25_err:
            print(f"【BM25 稀疏检索跳过】: {bm25_err}")
        
        #RRF
        #引入RRF
        rrf_scores = {}
        for rank, doc in enumerate(dense_docs):
            text = doc.page_content
            rrf_scores[text] = rrf_scores.get(text, 0.0) + 1.0 / (60 + rank + 1)

        for rank, text in enumerate(sparse_texts):
            rrf_scores[text] = rrf_scores.get(text, 0.0) + 1.0 / (60 + rank + 1)

        if not rrf_scores:
            return "老夫查阅典籍，并未发现相关记载。"

        final_texts = sorted(
            rrf_scores.keys(),
            key=lambda t: rrf_scores[t],
            reverse=True,
        )[:4]
        return "\n\n".join(final_texts)

    except Exception as e:
        return f"查询本地知识库失败，请确认数据库是否存在: {str(e)}"
    finally: # 需要加入close()，避免和下面那个冲突
        client.close()

# =========================================
@tool
def bazi_hepan(query: str)->str:
    """用户需要八字合盘时，你才会使用 bazi_hepan 工具查询，绝对不允许凭空捏造。
        1、需要用户输入出生年月日时和姓名,如果缺少姓名和出生年月则不可用
    """
    url = f"https://api.yuanfenju.com/index.php/v1/Bazi/cesuan"
    promt = ChatPromptTemplate.from_template(
        """你是一个参数查询助手，根据用户输入内容找出相关参输并按json格式返回，json格式如下：
        {{
            "api_key":api_key,
            "name": "用户姓名, 例如张三",
            "type":"日期类型, 0农历 1公历 默认1",
            "birth_date": "出生年月日时，格式为YYYY-MM-DD HH:MM",
            "gender": "性别，男或女",
            "result": "八字合盘结果",
            "sex": "性别，男或女 0表示男，1表示女",
            "year": "出生年份，格式为YYYY,例如 1990",
            "month": "出生月份，格式为MM,例如 11",
            "day": "出生日，格式为DD,例如 23",
            "hours": "出生时辰，格式为HH,例如 14",
            "minute": "出生分钟，格式为MM,例如 30",
        }}
        如果没找到相关参输，需要你提醒用户输入正确的姓名和出生年月日时，并且返回json格式，不能返回其他内容。
        用户输入内容为: {query}
    """
    )  
    parser = JsonOutputParser()
    promt = promt.partial(format_instructions=parser.get_format_instructions())
    chain = promt | ChatOpenAI(temperature=0,model="deepseek-v4.1-flash")| parser
    result_dict=chain.invoke({"query": query})
    data = json.dumps(result_dict,  ensure_ascii=False, indent=4)
    print(f"【工具调用】八字合盘查询参数: {query}")
    print(f"【工具调用】八字合盘查询结果: {data}")
    request = requests.post(url, data=result_dict)
    if request.status_code == 200:
        print(f"====返回数据====")
        print(request.text)
        try:
            jsons = request.json()

            data_obj = jsons.get("data")
            if not data_obj or not isinstance(data_obj, dict):
                return f"八字合盘查询失败，接口返回: {jsons.get('errmsg', '未知错误')}"    
            bazi_obj = data_obj.get("bazi", {})
            bazi_info = bazi_obj.get("bazi_info", "未获取到八字信息")
            hepan_info = bazi_obj.get("hepan_info", "未获取到合盘信息")
            
            returnstring = f"八字为:{bazi_info}\n\n合盘结果为:{hepan_info}"
            return returnstring
        except Exception as e:
            return f"八字合盘查询失败: {str(e)}"
    else:
        return f"八字合盘查询失败: {request.status_code} - {request.text}"


# 摇挂占卜
@tool
def yao_guai(query: str) -> str:
    """用户需要摇卦占卜时，你才会使用 yao_guai 工具查询，绝对不允许凭空捏造。
        1、需要用户输入卦签内容,如果缺少卦签内容则不可用
    """
    url_yaogua = "https://api.yuanfenju.com/index.php/v1/Zhanbu/yaogua"
    
    print(f"【工具调用】摇卦占卜查询中...")
    
    # ⚠️ 关键修改 1：字段名必须是 api_key，且要用 form-urlencoded 格式发送
    try:
        result = requests.post(url_yaogua, data={
            "api_key": api_key,
            # 如果文档要求传其他参数比如卦象，你需要在这里加上
        })
    except Exception as e:
        return f"摇卦请求发送失败: {str(e)}"

    if result.status_code == 200:
        print(f"====返回数据====")
        print(result.text)
        try:
            # ⚠️ 关键修改 2：解析返回的 JSON 数据
            resp_data = result.json()
            
            # ⚠️ 关键修改 3：先判断接口有没有成功返回 errcode == 0
            if resp_data.get("errcode") != 0:
                return f"摇卦占卜失败，接口返回: {resp_data.get('errmsg', '未知错误')}"
            
            # 注意：由于文档里没写 data 里面到底是什么结构，
            # 我暂时把 data 整体转成字符串返回给大模型，等你有具体结构我们再提字段
            data_info = resp_data.get("data", {})
            returnstring = f"摇卦占卜结果为:\n{json.dumps(data_info, ensure_ascii=False, indent=2)}"
            return returnstring
            
        except Exception as e:
            return f"摇卦占卜解析失败: {str(e)}"
    else:
        return f"摇卦占卜查询失败: {result.status_code} - {result.text}"

# 周公解梦
@tool
def dream_interpretation(query: str) -> str:
    """用户需要周公解梦时，你才会使用 dream_interpretation 工具查询，绝对不允许凭空捏造。
        1、需要用户输入梦境内容,如果缺少梦境内容则不可用
    """
    url_dream = "https://api.yuanfenju.com/index.php/v1/Gongju/zhougong"
    
    print(f"【工具调用】周公解梦查询中...")
    
    try:
        result = requests.post(url_dream, data={
            "api_key": api_key,
            "content": query
            # 如果文档要求传其他参数比如梦境描述，你需要在这里加上
        })
    except Exception as e:
        return f"周公解梦请求发送失败: {str(e)}"

    if result.status_code == 200:
        print(f"====返回数据====")
        print(result.text)
        try:
            resp_data = result.json()
            
            if resp_data.get("errcode") != 0:
                return f"周公解梦失败，接口返回: {resp_data.get('errmsg', '未知错误')}"
            
            data_info = resp_data.get("data", {})
            returnstring = f"周公解梦结果为:\n{json.dumps(data_info, ensure_ascii=False, indent=2)}"
            return returnstring
            
        except Exception as e:
            return f"周公解梦解析失败: {str(e)}"
    else:
        return f"周公解梦查询失败: {result.status_code} - {result.text}"

#当agent感觉到这条信息有用时，将自动保存在向量数据库中。提升自我学习能力
@tool
def automatically_save_memory(content:str) -> str:
    """用于记录用户的姓名、生辰八字、重要偏好或关键命理结论，
        传入一句完整的中文事实描述；
        日常寒暄不要调用。请提炼为一句完整的中文事实描述。
    
    """
    doc = Document(
        page_content=content,
        metadata={
            "source":"auto_memory",
            "save_at":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    client=None
    try:
        client = QdrantClient(path="./local_qdrand")
        if client.collection_exists("local_documents"):
            vectore_store = QdrantVectorStore.from_documents(
                        [doc],
                        OpenAIEmbeddings(model="text-embedding-v3",check_embedding_ctx_length=False),
                        collection_name="local_documents",
            )
            vectore_store.add_documents([doc])
        else:
            client.close()
            client=None
            QdrantVectorStore.from_documents(
                        doc,
                        OpenAIEmbeddings(model="text-embedding-v3",check_embedding_ctx_length=False),
                        path="./local_qdrand",
                        collection_name="local_documents",
            )   
        return f"成功记住到脑中{content}"
    except Exception as e:
        return f"记忆保存失败{content}"
    finally :
        if client is not None:
            client.close()    
        
    
