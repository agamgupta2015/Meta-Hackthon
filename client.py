"""
EmailTriageEnv — HTTP + WebSocket client.

Usage
-----
# Async (recommended)
import asyncio
from client import EmailTriageEnv, EmailAction

async def main():
    async with EmailTriageEnv(base_url="http://localhost:8000") as env:
        obs = await env.reset(task_id="triage")
        print(obs.subject)

        action = EmailAction(category="urgent", action="escalate")
        obs = await env.step(action)
        print(obs.reward)

asyncio.run(main())

# Sync wrapper
with EmailTriageEnv(base_url="http://localhost:8000").sync() as env:
    obs = env.reset(task_id="triage")
    obs = env.step(EmailAction(category="urgent", action="escalate"))
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager, contextmanager
from typing import Optional

import requests
import websockets

from models import EmailAction, EmailObservation, EmailState


def _parse_obs(d: dict) -> EmailObservation:
    return EmailObservation(
        email_id=d.get("email_id", ""),
        subject=d.get("subject", ""),
        sender=d.get("sender", ""),
        body=d.get("body", ""),
        timestamp=d.get("timestamp", ""),
        thread_history=d.get("thread_history", []),
        task_id=d.get("task_id", ""),
        instructions=d.get("instructions", ""),
        step=d.get("step", 0),
        done=d.get("done", False),
        reward=d.get("reward"),
        metadata=d.get("metadata", {}),
    )


def _parse_state(d: dict) -> EmailState:
    return EmailState(
        episode_id=d.get("episode_id"),
        task_id=d.get("task_id", ""),
        step_count=d.get("step_count", 0),
        total_steps=d.get("total_steps", 5),
        cumulative_reward=d.get("cumulative_reward", 0.0),
        scores=d.get("scores", []),
    )


# ---------------------------------------------------------------------------
# Async client
# ---------------------------------------------------------------------------

class EmailTriageEnv:
    """Async client for the Email Triage environment."""

    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip("/")
        self._ws_url = self.base_url.replace("http://", "ws://").replace("https://", "wss://") + "/ws"
        self._ws = None

    async def __aenter__(self):
        self._ws = await websockets.connect(self._ws_url)
        return self

    async def __aexit__(self, *_):
        if self._ws:
            await self._ws.close()

    async def reset(self, task_id: str = "classify", seed: Optional[int] = None) -> EmailObservation:
        msg = {"type": "reset", "task_id": task_id}
        if seed is not None:
            msg["seed"] = seed
        await self._ws.send(json.dumps(msg))
        resp = json.loads(await self._ws.recv())
        return _parse_obs(resp["observation"])

    async def step(self, action: EmailAction) -> EmailObservation:
        msg = {
            "type":       "step",
            "category":   action.category,
            "action":     action.action,
            "reply_body": action.reply_body,
            "metadata":   action.metadata,
        }
        await self._ws.send(json.dumps(msg))
        resp = json.loads(await self._ws.recv())
        return _parse_obs(resp["observation"])

    async def get_state(self) -> EmailState:
        await self._ws.send(json.dumps({"type": "state"}))
        resp = json.loads(await self._ws.recv())
        return _parse_state(resp["state"])

    # ------------------------------------------------------------------
    # Sync wrapper
    # ------------------------------------------------------------------

    def sync(self) -> "_SyncEmailTriageEnv":
        return _SyncEmailTriageEnv(self.base_url)


class _SyncEmailTriageEnv:
    """Synchronous wrapper around the async client."""

    def __init__(self, base_url: str):
        self._base = base_url.rstrip("/")

    def __enter__(self):
        self._loop = asyncio.new_event_loop()
        self._env = EmailTriageEnv(self._base)
        self._loop.run_until_complete(self._env.__aenter__())
        return self

    def __exit__(self, *args):
        self._loop.run_until_complete(self._env.__aexit__(*args))
        self._loop.close()

    def reset(self, task_id: str = "classify", seed: Optional[int] = None) -> EmailObservation:
        return self._loop.run_until_complete(self._env.reset(task_id=task_id, seed=seed))

    def step(self, action: EmailAction) -> EmailObservation:
        return self._loop.run_until_complete(self._env.step(action))

    def get_state(self) -> EmailState:
        return self._loop.run_until_complete(self._env.get_state())


# ---------------------------------------------------------------------------
# HTTP-only client (no WebSocket — useful for quick scripts)
# ---------------------------------------------------------------------------

class EmailTriageEnvHTTP:
    """Stateless HTTP client. No persistent connection."""

    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip("/")

    def reset(self, task_id: str = "classify", seed: Optional[int] = None) -> EmailObservation:
        payload = {"task_id": task_id}
        if seed is not None:
            payload["seed"] = seed
        r = requests.post(f"{self.base_url}/reset", json=payload, timeout=30)
        r.raise_for_status()
        return _parse_obs(r.json())

    def step(self, action: EmailAction) -> EmailObservation:
        payload = {
            "category":   action.category,
            "action":     action.action,
            "reply_body": action.reply_body,
            "metadata":   action.metadata,
        }
        r = requests.post(f"{self.base_url}/step", json=payload, timeout=30)
        r.raise_for_status()
        return _parse_obs(r.json())

    def get_state(self) -> EmailState:
        r = requests.get(f"{self.base_url}/state", timeout=30)
        r.raise_for_status()
        return _parse_state(r.json())
