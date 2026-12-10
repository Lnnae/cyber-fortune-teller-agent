import os
import dashscope
from dotenv import load_dotenv
load_dotenv()

client = dashscope.Client(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    region="cn-beijing",
)

stream_result = client.audio.tts.http.stream(
    "昨天好开心，但是今天下雨了难过。",
    model="qwen-audio-3.1-tts-plus",
    voice="longanlingxin_v3.1",   #
    format="mp3",
    sample_rate=24000,
    extra_body={
        "instruction": "语气沉稳沧桑，语速偏慢，通常情感不一定，会根据文字来决定语气",  # 可选：自由指令控制语气
        "rate": 0.95,
    },
)
audio_chunks = [chunk.audio for chunk in stream_result if chunk.audio]
with open("master_reply.mp3", "wb") as f:
    f.write(b"".join(audio_chunks))

print("生成成功：master_reply.mp3")