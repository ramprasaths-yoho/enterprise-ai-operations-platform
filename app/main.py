import os, time, secrets
from collections import defaultdict, deque
from typing import Literal
from dotenv import load_dotenv
from fastapi import FastAPI, Depends, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from .ml import Models
from .rag import Index
from .agent import Agent

load_dotenv()
app = FastAPI(title="Customer operations platform")
models, index = Models(), Index()
agent = Agent(models, index, os.getenv("DB_PATH", "ops.db"))
hits = defaultdict(deque)

def auth(x_api_key: str = Header("")):
    key = os.getenv("APP_API_KEY")
    if not key or not secrets.compare_digest(x_api_key.encode(), key.encode()):
        raise HTTPException(401, "Invalid API key")
    q, now = hits[x_api_key], time.time()
    while q and q[0] < now-60: q.popleft()
    if len(q) >= int(os.getenv("RATE_LIMIT", "60")): raise HTTPException(429, "Rate limit reached")
    q.append(now)

class Customer(BaseModel):
    tenure_months: int = Field(ge=0, le=600)
    monthly_spend: float = Field(ge=0)
    tickets: int = Field(ge=0)
    plan: Literal["basic", "pro", "enterprise"]
class Text(BaseModel): text: str = Field(min_length=1, max_length=4000)
class Decision(BaseModel): approve: bool

@app.get("/")
def home(): return FileResponse("static/index.html")
@app.get("/health")
def health(): return {"status": "ok"}
P = [Depends(auth)]
@app.get("/metrics", dependencies=P)
def metrics(): return models.metrics
@app.post("/predict/churn", dependencies=P)
def churn(c: Customer): return models.predict_churn(c.model_dump())
@app.post("/predict/ticket", dependencies=P)
def ticket(t: Text): return models.predict_ticket(t.text)
@app.post("/search", dependencies=P)
def search(t: Text): return index.search(t.text)
@app.post("/chat", dependencies=P)
def chat(t: Text): return StreamingResponse((w+" " for w in index.answer(t.text).split()), media_type="text/plain")
@app.post("/agent/run", dependencies=P)
def run(t: Text): return agent.run(t.text)
@app.post("/agent/approve/{aid}", dependencies=P)
def approve(aid: str, d: Decision):
    r = agent.resolve(aid, d.approve)
    if r is None: raise HTTPException(409, "Action not found, expired or already resolved")
    return r
