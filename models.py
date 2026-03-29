"""
Email Triage Environment — Typed Models
Action, Observation, State following the OpenEnv spec.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Base stubs (mirrors openenv core; import from openenv if installed)
# ---------------------------------------------------------------------------

@dataclass
class Action:
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Observation:
    done: bool = False
    reward: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class State:
    episode_id: Optional[str] = None
    step_count: int = 0


# ---------------------------------------------------------------------------
# Email Triage — Action
# ---------------------------------------------------------------------------

@dataclass
class EmailAction(Action):
    """
    Agent's response to a single email.

    Fields
    ------
    category    : one of  urgent | reply_needed | info_only | spam
    action      : one of  reply | archive | escalate | delete
    reply_body  : free-text reply (required for task 'full_triage', ignored otherwise)
    metadata    : arbitrary key-value pairs (pass-through)
    """
    category: str = ""          # urgent | reply_needed | info_only | spam
    action: str = ""            # reply | archive | escalate | delete
    reply_body: str = ""        # draft reply text (task 3 only)
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Allowed values — used for validation
    VALID_CATEGORIES = {"urgent", "reply_needed", "info_only", "spam"}
    VALID_ACTIONS    = {"reply", "archive", "escalate", "delete"}


# ---------------------------------------------------------------------------
# Email Triage — Observation
# ---------------------------------------------------------------------------

@dataclass
class EmailObservation(Observation):
    """
    Everything the agent sees for one step.

    Fields
    ------
    email_id        : unique id for this email
    subject         : email subject line
    sender          : sender display name + address
    body            : full email body
    timestamp       : ISO-8601 string
    thread_history  : list of prior emails in the thread (each a dict with
                      keys: sender, subject, body, timestamp)
    task_id         : which task is active — classify | triage | full_triage
    instructions    : natural-language task instructions shown to the agent
    step            : current step index (0-based)
    done            : True when episode is over
    reward          : reward earned for the PREVIOUS step (None on first step)
    metadata        : pass-through dict
    """
    email_id: str = ""
    subject: str = ""
    sender: str = ""
    body: str = ""
    timestamp: str = ""
    thread_history: List[Dict[str, Any]] = field(default_factory=list)
    task_id: str = ""
    instructions: str = ""
    step: int = 0
    done: bool = False
    reward: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Email Triage — State
# ---------------------------------------------------------------------------

@dataclass
class EmailState(State):
    """
    Episode-level metadata.

    Fields
    ------
    episode_id      : UUID for this episode
    task_id         : classify | triage | full_triage
    step_count      : steps taken so far
    total_steps     : total steps in this episode
    cumulative_reward : sum of all step rewards so far
    scores          : per-step reward breakdown
    """
    episode_id: Optional[str] = None
    task_id: str = ""
    step_count: int = 0
    total_steps: int = 5
    cumulative_reward: float = 0.0
    scores: List[Dict[str, float]] = field(default_factory=list)
