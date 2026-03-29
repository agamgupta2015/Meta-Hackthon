"""
inference.py — Baseline inference script for the Email Triage Environment.

Reads credentials from environment variables:
  API_BASE_URL   — OpenAI-compatible endpoint  (e.g. https://api.openai.com/v1)
  MODEL_NAME     — model identifier             (e.g. gpt-4o-mini)
  HF_TOKEN       — Hugging Face token           (unused here, but required by spec)
  ENV_BASE_URL   — email triage server URL      (default: http://localhost:8000)

Runs all 3 tasks (classify / triage / full_triage), 5 emails each,
and prints a score table.  Exit code 0 on success.

Usage:
  API_BASE_URL=https://api.openai.com/v1 \
  MODEL_NAME=gpt-4o-mini \
  python inference.py
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from typing import Optional

import requests
from openai import OpenAI

from models import EmailAction, EmailObservation
from client import EmailTriageEnvHTTP   # stateless HTTP client — no WebSocket needed


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME   = os.environ.get("MODEL_NAME",   "gpt-4o-mini")
ENV_BASE_URL = os.environ.get("ENV_BASE_URL", "http://localhost:8000")

TASKS = ["classify", "triage", "full_triage"]
EPISODES_PER_TASK = 1   # one episode = 5 emails
SEED = 7                # reproducibility


# ---------------------------------------------------------------------------
# LLM helper
# ---------------------------------------------------------------------------

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "sk-placeholder"),
                base_url=API_BASE_URL)


def call_llm(system_prompt: str, user_prompt: str, max_tokens: int = 512) -> str:
    """Call the LLM and return the raw text response."""
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        max_tokens=max_tokens,
        temperature=0.0,
    )
    return response.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# Action parser
# ---------------------------------------------------------------------------

def parse_action(text: str, task_id: str) -> EmailAction:
    """
    Extract category / action / reply_body from the LLM's JSON response.
    Falls back to empty strings if parsing fails.
    """
    # Strip markdown code fences
    clean = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()

    try:
        data = json.loads(clean)
    except json.JSONDecodeError:
        # Try to extract a JSON object with regex
        m = re.search(r"\{.*\}", clean, re.DOTALL)
        if m:
            try:
                data = json.loads(m.group())
            except Exception:
                data = {}
        else:
            data = {}

    return EmailAction(
        category=str(data.get("category", "")).lower(),
        action=str(data.get("action", "")).lower(),
        reply_body=str(data.get("reply_body", "")),
    )


# ---------------------------------------------------------------------------
# Per-task system prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPTS = {
    "classify": (
        "You are an expert email triage assistant. "
        "Classify the email into EXACTLY ONE category: urgent | reply_needed | info_only | spam. "
        "Respond with valid JSON only, no extra text. Example: {\"category\": \"urgent\"}"
    ),
    "triage": (
        "You are an expert email triage assistant. "
        "1. Classify the email: urgent | reply_needed | info_only | spam\n"
        "2. Choose the best action: reply | archive | escalate | delete\n"
        "Respond with valid JSON only. Example: {\"category\": \"urgent\", \"action\": \"escalate\"}"
    ),
    "full_triage": (
        "You are an expert email triage assistant. "
        "1. Classify the email: urgent | reply_needed | info_only | spam\n"
        "2. Choose action: reply | archive | escalate | delete\n"
        "3. Draft a professional reply (50–300 words).\n"
        "Respond with valid JSON only. Example:\n"
        "{\"category\": \"reply_needed\", \"action\": \"reply\", \"reply_body\": \"Dear ...\"}"
    ),
}


# ---------------------------------------------------------------------------
# Run one task
# ---------------------------------------------------------------------------

def run_task(task_id: str, env: EmailTriageEnvHTTP) -> dict:
    print(f"\n{'='*60}")
    print(f"  Task: {task_id}")
    print(f"{'='*60}")

    system_prompt = SYSTEM_PROMPTS[task_id]
    obs = env.reset(task_id=task_id, seed=SEED)
    step_scores = []

    while not obs.done:
        user_prompt = (
            f"Email #{obs.step + 1}\n"
            f"From: {obs.sender}\n"
            f"Subject: {obs.subject}\n\n"
            f"{obs.body}"
        )
        if obs.thread_history:
            thread_text = "\n---\n".join(
                f"From: {m['sender']}\nSubject: {m['subject']}\n{m['body']}"
                for m in obs.thread_history
            )
            user_prompt = f"Thread history:\n{thread_text}\n\n---\n\nLatest email:\n{user_prompt}"

        llm_response = call_llm(system_prompt, user_prompt)
        action = parse_action(llm_response, task_id)

        print(f"\n  Email {obs.step + 1}: {obs.subject[:55]}...")
        print(f"  → category='{action.category}'  action='{action.action}'", end="")
        if action.reply_body:
            print(f"  reply_words={len(action.reply_body.split())}", end="")
        print()

        obs = env.step(action)
        if obs.reward is not None:
            step_scores.append(obs.reward)
            print(f"     reward: {obs.reward:.3f}")

    avg = sum(step_scores) / len(step_scores) if step_scores else 0.0
    print(f"\n  Task score: {avg:.4f}  (steps: {step_scores})")
    return {"task_id": task_id, "score": round(avg, 4), "step_scores": step_scores}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Email Triage Environment — Baseline Inference")
    print(f"Model:  {MODEL_NAME}")
    print(f"Server: {ENV_BASE_URL}")

    # Quick health check
    try:
        resp = requests.get(f"{ENV_BASE_URL}/health", timeout=10)
        resp.raise_for_status()
        print(f"Server status: {resp.json()['status']}")
    except Exception as e:
        print(f"ERROR: Cannot reach environment server at {ENV_BASE_URL}")
        print(f"       {e}")
        print("       Start the server with:  uvicorn server.app:app --port 8000")
        sys.exit(1)

    env = EmailTriageEnvHTTP(base_url=ENV_BASE_URL)
    results = []

    for task_id in TASKS:
        result = run_task(task_id, env)
        results.append(result)
        time.sleep(0.5)   # brief pause between tasks

    # Summary table
    print(f"\n{'='*60}")
    print("  BASELINE SCORES")
    print(f"{'='*60}")
    print(f"  {'Task':<18}  {'Score':>8}")
    print(f"  {'-'*18}  {'-'*8}")
    for r in results:
        print(f"  {r['task_id']:<18}  {r['score']:>8.4f}")
    overall = sum(r["score"] for r in results) / len(results)
    print(f"  {'-'*18}  {'-'*8}")
    print(f"  {'OVERALL':<18}  {overall:>8.4f}")
    print(f"{'='*60}\n")

    # Machine-readable output
    output = {"model": MODEL_NAME, "tasks": results, "overall": round(overall, 4)}
    with open("baseline_scores.json", "w") as f:
        json.dump(output, f, indent=2)
    print("Scores written to baseline_scores.json")


if __name__ == "__main__":
    main()
