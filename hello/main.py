"""배포 연습용 최소 앱. 화면 한 장과 /health, /slow 만 있고 AI를 부르지 않는다."""
import asyncio

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

app = FastAPI()


@app.get("/", response_class=HTMLResponse)
def home():
    return "<h1>안녕하세요, hello 앱입니다</h1>"


@app.get("/health")
def health():
    return {"status": "ok"}


SLOW_SECONDS = 2


@app.get("/slow")
async def slow():
    # 기다리는 동안 이벤트 루프를 놓아 주어 다른 요청이 막히지 않는다
    await asyncio.sleep(SLOW_SECONDS)
    return {"status": "ok"}
