import asyncio

import uvicorn
from fastapi import FastAPI, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 用Pydantic模型接收POST请求体，可以验证数据格式
class QueryRequest(BaseModel):
    session_id: str
    query: str


@app.post("/submit_query")
async def submit(query_request: QueryRequest, background_tasks: BackgroundTasks):
    session_id = query_request.session_id
    query = query_request.query

    # 启动异步任务
    background_tasks.add_task(gift_task, session_id, query)
    return {"message": "前台：已收到您的评价，请等待小礼品发放..."}


# 异步队列存储每个会话的待推送数据（key: session_id, value: asyncio.Queue）
task_queues = {}


async def gift_task(session_id: str, query: str):
    # 为当前会话创一个专属的异步队列
    queue = asyncio.Queue()
    task_queues[session_id] = queue

    # 模拟准备5个小礼物
    for i in range(5):
        # 模拟异步任务耗时
        print(f"服务员：开始准备第{i + 1}份小礼物")
        await asyncio.sleep(1)
        print(f"服务员：第{i + 1}份小礼物准备完成")

        # 组织事件类型：进行中
        progress_msg = {
            "event": "progress",
            "data": f"服务员：您好，这是订单为{session_id}的有关【{query}】评价的第{i + 1}份小礼物，请收下"
        }

        # 添加数据到队列（当队列已满时，会等待直到有空间可用）
        await queue.put(progress_msg)

    # 添加结束标识：已完成
    complete_msg = {
        "event": "complete",
        "data": f"服务员：您好，订单为{session_id}的有关【{query}】评价的小礼物已发放完毕"
    }
    await queue.put(complete_msg)
    await queue.put(None)


@app.get("/stream/{session_id}")
async def stream(session_id: str):
    async def event_generator():
        try:
            # 等待队列创建：当task_queues中没有session_id的时候，等待0.1秒轮询查询一下
            while session_id not in task_queues:
                await asyncio.sleep(0.1)

            queue = task_queues[session_id]
            while True:
                # 获取队列中的数据（当队列为空时，会等待直到有数据可用）
                data = await queue.get()

                # 当收到结束标志，则退出循环
                if data is None:
                    break

                # 模拟异常
                # 1 / 0

                # 将数据推到前端
                yield f"event: {data['event']}\n"
                yield f"data: {data['data']}\n\n"
        except Exception as e:
            yield "event: error\n"
            yield f"data: 报错啦！！！\n"
            yield f"data: {str(e)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8000)
