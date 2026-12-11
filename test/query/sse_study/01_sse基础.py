import asyncio

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

"""
1. sse应用场景：
    SSE是单向通信（服务器→客户端），适合实时推送通知、日志、进度等场景

2. sse标准字段：
    data - 消息数据内容
        必需字段，承载实际传输的数据
        可以是任意字符串（通常使用JSON格式）
        多行数据时，每行都以 data: 开头
    event - 事件类型名称
        可选字段，用于自定义事件类型
        客户端可通过 addEventListener(eventType, callback) 监听特定事件
        不指定时，触发默认的 message 事件
    id - 事件ID标识
        可选字段，用于标识当前事件
        浏览器会自动记录最后接收的ID
        连接断开重连时，通过 Last-Event-ID 请求头发送给服务器
    retry - 重连时间间隔
        可选字段，单位是毫秒
        指定连接断开后，客户端重新连接前的等待时间
        例如：retry: 5000 表示5秒后重连
"""

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/simple_stream")
async def simple_stream():
    # 定义生成器
    async def event_generator():
        for i in range(5):
            # yield：返回一段数据
            # return：一次性返回所有数据，然后结束
            # \n\n：消息结束的分隔符
            yield f"data: 这是第{i + 1}条推送到前端的数据\n\n"
            # 异步休眠，不会阻塞整个服务的其他请求
            await asyncio.sleep(1)
        yield "data: [END]\n\n"

    # StreamingResponse：FastAPI提供的专门用于“流式返回数据”的响应类
    return StreamingResponse(event_generator(), media_type="text/event-stream")

if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8000)
