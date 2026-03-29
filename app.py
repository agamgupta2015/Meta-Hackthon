"""
FastAPI server for the Email Triage Environment.

Endpoints
---------
GET  /health          — liveness check
POST /reset           — start a new episode (stateless HTTP)
POST /step            — execute one action   (stateless HTTP)
GET  /state           — episode metadata     (HTTP, uses last WS session)
WS   /ws              — persistent WebSocket session (preferred)
GET  /docs            — OpenAPI docs (auto-generated)
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Make sure parent dir is on path so `models` and `server.*` resolve
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models import EmailAction, EmailObservation, EmailState
from server.environment import EmailTriageEnvironment


# ---------------------------------------------------------------------------
# Pydantic request / response schemas (HTTP layer)
# ---------------------------------------------------------------------------

class ResetRequest(BaseModel):
    task_id: str = "classify"   # classify | triage | full_triage
    seed: Optional[int] = None


class StepRequest(BaseModel):
    category: str = ""
    action: str = ""
    reply_body: str = ""
    metadata: Dict[str, Any] = {}


def obs_to_dict(obs: EmailObservation) -> dict:
    return {
        "email_id":       obs.email_id,
        "subject":        obs.subject,
        "sender":         obs.sender,
        "body":           obs.body,
        "timestamp":      obs.timestamp,
        "thread_history": obs.thread_history,
        "task_id":        obs.task_id,
        "instructions":   obs.instructions,
        "step":           obs.step,
        "done":           obs.done,
        "reward":         obs.reward,
        "metadata":       obs.metadata,
    }


def state_to_dict(state: EmailState) -> dict:
    return {
        "episode_id":         state.episode_id,
        "task_id":            state.task_id,
        "step_count":         state.step_count,
        "total_steps":        state.total_steps,
        "cumulative_reward":  state.cumulative_reward,
        "scores":             state.scores,
    }


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

# One shared env for stateless HTTP endpoints (fine for single-worker dev)
_http_env = EmailTriageEnvironment()

app = FastAPI(
    title="Email Triage Environment",
    description="OpenEnv-compliant email triage environment for RL training.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# HTTP endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/reset")
async def reset(req: ResetRequest):
    obs = _http_env.reset(task_id=req.task_id, seed=req.seed)
    return obs_to_dict(obs)


@app.post("/step")
async def step(req: StepRequest):
    action = EmailAction(
        category=req.category,
        action=req.action,
        reply_body=req.reply_body,
        metadata=req.metadata,
    )
    try:
        obs = _http_env.step(action)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return obs_to_dict(obs)


@app.get("/state")
async def state():
    return state_to_dict(_http_env.state)


# ---------------------------------------------------------------------------
# WebSocket endpoint — one isolated env per connection
# ---------------------------------------------------------------------------

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    env = EmailTriageEnvironment()   # fresh env per session

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            msg_type = msg.get("type", "")

            if msg_type == "reset":
                task_id = msg.get("task_id", "classify")
                seed    = msg.get("seed", None)
                obs = env.reset(task_id=task_id, seed=seed)
                await websocket.send_json({
                    "type": "observation",
                    "observation": obs_to_dict(obs),
                })

            elif msg_type == "step":
                action = EmailAction(
                    category=msg.get("category", ""),
                    action=msg.get("action", ""),
                    reply_body=msg.get("reply_body", ""),
                    metadata=msg.get("metadata", {}),
                )
                try:
                    obs = env.step(action)
                except RuntimeError as e:
                    await websocket.send_json({"type": "error", "detail": str(e)})
                    continue
                await websocket.send_json({
                    "type": "observation",
                    "observation": obs_to_dict(obs),
                })

            elif msg_type == "state":
                await websocket.send_json({
                    "type": "state",
                    "state": state_to_dict(env.state),
                })

            else:
                await websocket.send_json({
                    "type": "error",
                    "detail": f"Unknown message type '{msg_type}'. Use: reset | step | state",
                })

    except WebSocketDisconnect:
        pass   # Client disconnected — env is garbage-collected


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    host    = os.environ.get("HOST", "0.0.0.0")
    port    = int(os.environ.get("PORT", "8000"))
    workers = int(os.environ.get("WORKERS", "1"))

    uvicorn.run(
        "server.app:app",
        host=host,
        port=port,
        workers=workers,
        log_level="info",
    )
