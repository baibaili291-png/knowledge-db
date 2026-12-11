import asyncio

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/simple_stream/{session_id}")
async def simple_stream(session_id: str):
    async def event_generator():
        for i in range(5):
            yield f"data: 这是第{i + 1}条推送到前端的数据\n\n"
            await asyncio.sleep(1)
        yield "data: [END]\n\n"

    # 前端传会话id，后端按id返回专属消息
    if session_id == "ghr":
        return StreamingResponse(event_generator(), media_type="text/event-stream")
    else:
        return {"message": "无效的会话id"}

if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8000)
