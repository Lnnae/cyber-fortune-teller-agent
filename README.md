# 陈玉楼 · 赛博算命馆（Cyber Fortune-Teller Agent）

基于 **FastAPI + LangChain v1 / LangGraph + Qdrant 混合检索 + 阿里云百炼（LLM / ASR）+ Edge-TTS** 构建的多模态智能算命助手，提供单页 Web 聊天界面，支持流式输出、语音提问、自动语音播报与跨轮次记忆持久化。

## 核心特性

- **Agent 编排与中间件**：基于 LangChain `create_agent` 集成 `ModelCallLimitMiddleware`（对话轮次与单次调用防死循环限制）和 `TodoListMiddleware`。
- **Skills 渐进式加载**：将八字合盘（`bazi`）、摇卦占卜（`yaogua`）、周公解梦（`dream`）业务规范拆分至 `skills/*/SKILL.md`，通过 `load_skill` 工具按需加载，精简主提示词。
- **混合检索（Hybrid Search）**：基于本地 **Qdrant** 向量语义检索 + **jieba 中文分词 BM25** 稀疏检索 + **RRF（倒数排名融合）**，支持本地典籍查询与个人长期记忆召回。
- **多会话持久化**：使用 LangGraph `SqliteSaver`（`agent_memory.db`）保存各 `thread_id` 会话历史，并通过 `trim_history` 控制上下文窗口长度。
- **多模态语音交互**：
  - **语音转文字（STT）**：前端浏览器原生采集 16kHz 单声道 WAV 音频，调用百炼 `qwen-audio-3.1-asr-flash-message` 转写并回填输入框供确认编辑。
  - **文字转语音（TTS）**：回答流式输出完成后自动调用 `edge-tts`（`zh-CN-YunjianNeural`）合成语音播报。
- **单页智能路由前端**：统一聊天框自动识别三种意图——粘贴网页链接自动抓取入库（`/add_url`）、情绪倾诉走情绪分析（`/analyze_emotion`）、常规提问走 SSE 流式问答（`/chat_stream`）。

## 目录结构

```text
FastAPIProject/
├── main.py              # FastAPI 主服务、Master Agent 与接口路由
├── My_tools.py          # 工具集（load_skill / Qdrant+BM25 混合检索 / 八字 / 摇卦 / 解梦 / 搜索）
├── index.html           # 单页前端界面（SSE 流式、16kHz WAV 录音、自动 TTS 播报）
├── skills/              # Agent Skills 规范目录
│   ├── bazi/SKILL.md
│   ├── yaogua/SKILL.md
│   └── dream/SKILL.md
├── .env.example         # 环境变量示例
└── requirements.txt     # Python 依赖清单