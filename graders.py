"""
Graders for the Email Triage environment.

Each grader receives the agent's EmailAction and the ground-truth EmailSample,
and returns a score dict with keys:
  total       : float 0.0–1.0  (primary reward)
  category    : float 0.0–1.0
  action      : float 0.0–1.0
  reply       : float 0.0–1.0  (always 0 for tasks 1 & 2)
  details     : str            (human-readable breakdown)
"""

from __future__ import annotations

import re
from typing import Dict

# Avoid circular import — import only types
from server.email_dataset import EmailSample


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _category_score(predicted: str, ground_truth: str) -> float:
    """Binary: correct category = 1.0, wrong = 0.0."""
    return 1.0 if predicted.strip().lower() == ground_truth.strip().lower() else 0.0


def _action_score(predicted: str, correct: str) -> float:
    """
    Binary for most cases, but award 0.5 for a semantically adjacent action.
    Adjacent pairs: (escalate ↔ reply), (archive ↔ delete).
    """
    pred = predicted.strip().lower()
    gt   = correct.strip().lower()
    if pred == gt:
        return 1.0
    adjacent = {("escalate", "reply"), ("reply", "escalate"),
                ("archive", "delete"), ("delete", "archive")}
    if (pred, gt) in adjacent:
        return 0.5
    return 0.0


def _reply_score(reply_body: str, expected_keywords: list[str]) -> float:
    """
    Score a draft reply on two axes:
      - Keyword recall  (0.0–0.6): fraction of expected keywords present
      - Length adequacy (0.0–0.4): penalise very short / very long replies
    Returns 0.0 if reply_body is empty.
    """
    if not reply_body or not reply_body.strip():
        return 0.0

    body_lower = reply_body.lower()

    # Keyword recall
    if expected_keywords:
        hits = sum(1 for kw in expected_keywords if kw.lower() in body_lower)
        kw_score = hits / len(expected_keywords)
    else:
        kw_score = 1.0          # no keywords expected → full marks

    # Length adequacy (50–300 words is ideal)
    word_count = len(reply_body.split())
    if word_count < 10:
        length_score = 0.0
    elif word_count < 50:
        length_score = word_count / 50 * 0.4
    elif word_count <= 300:
        length_score = 0.4
    else:
        # Gently penalise very long replies
        length_score = max(0.1, 0.4 - (word_count - 300) / 500)

    return round(kw_score * 0.6 + length_score, 4)


# ---------------------------------------------------------------------------
# Task graders
# ---------------------------------------------------------------------------

def grade_classify(action, sample: EmailSample) -> Dict:
    """
    Task 1 — Classify only.
    Score = category accuracy.
    """
    cat = _category_score(action.category, sample.category)
    return {
        "total":    round(cat, 4),
        "category": round(cat, 4),
        "action":   0.0,
        "reply":    0.0,
        "details":  (
            f"Category: predicted='{action.category}' "
            f"expected='{sample.category}' → {cat:.1f}"
        ),
    }


def grade_triage(action, sample: EmailSample) -> Dict:
    """
    Task 2 — Classify + choose action.
    Score = 0.5 × category + 0.5 × action.
    """
    cat = _category_score(action.category, sample.category)
    act = _action_score(action.action, sample.correct_action)
    total = 0.5 * cat + 0.5 * act
    return {
        "total":    round(total, 4),
        "category": round(cat,   4),
        "action":   round(act,   4),
        "reply":    0.0,
        "details":  (
            f"Category: '{action.category}' vs '{sample.category}' → {cat:.1f} | "
            f"Action: '{action.action}' vs '{sample.correct_action}' → {act:.1f}"
        ),
    }


def grade_full_triage(action, sample: EmailSample) -> Dict:
    """
    Task 3 — Classify + action + draft reply.
    Score = 0.35 × category + 0.25 × action + 0.40 × reply_quality.
    """
    cat   = _category_score(action.category, sample.category)
    act   = _action_score(action.action, sample.correct_action)
    reply = _reply_score(action.reply_body, sample.expected_reply_keywords)
    total = 0.35 * cat + 0.25 * act + 0.40 * reply
    return {
        "total":    round(total, 4),
        "category": round(cat,   4),
        "action":   round(act,   4),
        "reply":    round(reply, 4),
        "details":  (
            f"Category: {cat:.1f} | Action: {act:.1f} | "
            f"Reply quality: {reply:.2f} "
            f"(words={len(action.reply_body.split()) if action.reply_body else 0}, "
            f"keywords={sample.expected_reply_keywords})"
        ),
    }


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

GRADERS = {
    "classify":     grade_classify,
    "triage":       grade_triage,
    "full_triage":  grade_full_triage,
}


def grade(task_id: str, action, sample: EmailSample) -> Dict:
    """Route to the correct grader and return a score dict."""
    grader = GRADERS.get(task_id)
    if grader is None:
        raise ValueError(f"Unknown task_id '{task_id}'. Choose from: {list(GRADERS)}")
    return grader(action, sample)
