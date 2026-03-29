"""
EmailTriageEnvironment — core environment logic.

Implements the OpenEnv Environment interface:
  reset()  → EmailObservation
  step()   → EmailObservation
  state    → EmailState (property)
"""

from __future__ import annotations

import uuid
from typing import Optional

from models import (
    EmailAction,
    EmailObservation,
    EmailState,
)
from server.email_dataset import sample_episode, EmailSample
from server.graders import grade


# ---------------------------------------------------------------------------
# Task instructions shown to the agent
# ---------------------------------------------------------------------------

TASK_INSTRUCTIONS = {
    "classify": (
        "You are an email triage assistant. For each email, classify it into exactly one category:\n"
        "  • urgent        — needs immediate human attention or action today\n"
        "  • reply_needed  — requires a substantive response, but not urgent\n"
        "  • info_only     — newsletters, confirmations, FYI threads; no action needed\n"
        "  • spam          — promotional, phishing, or irrelevant messages\n\n"
        "Respond with a JSON object: {\"category\": \"<label>\"}\n"
        "Only the 'category' field matters for scoring."
    ),
    "triage": (
        "You are an email triage assistant. For each email:\n"
        "1. Classify the email: urgent | reply_needed | info_only | spam\n"
        "2. Choose the best action: reply | archive | escalate | delete\n\n"
        "Action guide:\n"
        "  reply    — write a response to the sender\n"
        "  archive  — save it for reference, no response needed\n"
        "  escalate — forward to a manager or specialist immediately\n"
        "  delete   — remove it entirely (spam / irrelevant)\n\n"
        "Respond with a JSON object: {\"category\": \"<label>\", \"action\": \"<action>\"}"
    ),
    "full_triage": (
        "You are an expert email triage assistant. For each email:\n"
        "1. Classify: urgent | reply_needed | info_only | spam\n"
        "2. Choose action: reply | archive | escalate | delete\n"
        "3. Draft a professional reply (50–300 words) appropriate for the email.\n\n"
        "Respond with a JSON object:\n"
        "{\n"
        "  \"category\": \"<label>\",\n"
        "  \"action\": \"<action>\",\n"
        "  \"reply_body\": \"<your draft reply>\"\n"
        "}\n\n"
        "The reply will be graded on: keyword coverage, appropriate length, "
        "and professional tone."
    ),
}

EPISODE_LENGTH = 5   # emails per episode


class EmailTriageEnvironment:
    """Stateful email triage environment for one WebSocket session."""

    def __init__(self) -> None:
        self._episode_id: Optional[str] = None
        self._task_id: str = "classify"
        self._emails: list[EmailSample] = []
        self._step_idx: int = 0
        self._scores: list[dict] = []
        self._last_reward: Optional[float] = None

    # ------------------------------------------------------------------
    # OpenEnv interface
    # ------------------------------------------------------------------

    def reset(self, task_id: str = "classify", seed: Optional[int] = None) -> EmailObservation:
        """Start a new episode."""
        self._episode_id = str(uuid.uuid4())
        self._task_id = task_id
        self._step_idx = 0
        self._scores = []
        self._last_reward = None

        effective_seed = seed if seed is not None else int(self._episode_id.replace("-", "")[:8], 16)
        self._emails = sample_episode(task_id, seed=effective_seed, n=EPISODE_LENGTH)

        return self._make_observation(reward=None)

    def step(self, action: EmailAction) -> EmailObservation:
        """Execute one action and return the next observation."""
        if self._step_idx >= len(self._emails):
            raise RuntimeError("Episode is already done. Call reset() to start a new episode.")

        # Grade current step
        current_email = self._emails[self._step_idx]
        score = grade(self._task_id, action, current_email)
        self._scores.append(score)
        self._last_reward = score["total"]
        self._step_idx += 1

        return self._make_observation(reward=self._last_reward)

    @property
    def state(self) -> EmailState:
        """Return episode-level metadata."""
        return EmailState(
            episode_id=self._episode_id,
            task_id=self._task_id,
            step_count=self._step_idx,
            total_steps=EPISODE_LENGTH,
            cumulative_reward=round(sum(s["total"] for s in self._scores), 4),
            scores=self._scores,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_observation(self, reward: Optional[float]) -> EmailObservation:
        done = self._step_idx >= len(self._emails)

        if done:
            # Terminal observation — no email data
            return EmailObservation(
                email_id="",
                subject="",
                sender="",
                body="Episode complete.",
                timestamp="",
                thread_history=[],
                task_id=self._task_id,
                instructions=TASK_INSTRUCTIONS[self._task_id],
                step=self._step_idx,
                done=True,
                reward=reward,
                metadata={"final_score": self.state.cumulative_reward / EPISODE_LENGTH},
            )

        email = self._emails[self._step_idx]
        return EmailObservation(
            email_id=email.email_id,
            subject=email.subject,
            sender=email.sender,
            body=email.body,
            timestamp=email.timestamp,
            thread_history=email.thread_history,
            task_id=self._task_id,
            instructions=TASK_INSTRUCTIONS[self._task_id],
            step=self._step_idx,
            done=False,
            reward=reward,
            metadata={},
        )
