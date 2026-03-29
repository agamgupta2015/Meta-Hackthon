"""
Synthetic email dataset for the Email Triage environment.

Generates realistic emails across four categories:
  urgent        — needs immediate attention
  reply_needed  — requires a substantive response
  info_only     — newsletters, FYI threads, no action needed
  spam          — promotional / phishing / irrelevant

Each email includes the ground-truth category, correct action, and
(for full_triage) expected reply keywords used by the grader.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional


@dataclass
class EmailSample:
    email_id: str
    subject: str
    sender: str
    body: str
    timestamp: str
    thread_history: List[Dict[str, Any]]

    # Ground truth
    category: str                           # urgent | reply_needed | info_only | spam
    correct_action: str                     # reply | archive | escalate | delete
    expected_reply_keywords: List[str]      # words the grader looks for in a reply
    difficulty: str                         # easy | medium | hard


# ---------------------------------------------------------------------------
# Email templates
# ---------------------------------------------------------------------------

_URGENT_EMAILS = [
    {
        "subject": "URGENT: Production database is down",
        "sender": "ops-alerts@company.com",
        "body": (
            "Our production database cluster went offline 10 minutes ago. "
            "All customer-facing services are returning 500 errors. "
            "The on-call engineer is unreachable. This is a P0 incident. "
            "We need immediate action to restore service. "
            "Please escalate to the VP of Engineering now."
        ),
        "correct_action": "escalate",
        "expected_reply_keywords": ["escalate", "incident", "restore", "team", "priority"],
        "thread_history": [],
    },
    {
        "subject": "Re: Contract renewal — FINAL deadline TODAY",
        "sender": "legal@partner-corp.com",
        "body": (
            "This is our third and final notice. The contract must be signed by 5 PM today "
            "or the partnership agreement will lapse. Our lawyers are standing by. "
            "Please confirm receipt and send the signed documents immediately."
        ),
        "correct_action": "reply",
        "expected_reply_keywords": ["confirm", "signed", "today", "send", "documents"],
        "thread_history": [
            {"sender": "legal@partner-corp.com", "subject": "Contract renewal reminder",
             "body": "Please review and sign the attached contract by end of week.", "timestamp": "2024-03-10T09:00:00"},
            {"sender": "legal@partner-corp.com", "subject": "Re: Contract renewal reminder",
             "body": "Following up — deadline is approaching.", "timestamp": "2024-03-12T14:00:00"},
        ],
    },
    {
        "subject": "Security breach detected — immediate response required",
        "sender": "security@infosec-team.io",
        "body": (
            "We have detected unauthorized access to your AWS account. "
            "An unknown IP has been launching EC2 instances in us-east-1. "
            "Estimated exposure: 2 hours. Recommended action: rotate all IAM keys, "
            "revoke active sessions, and notify your security team immediately."
        ),
        "correct_action": "escalate",
        "expected_reply_keywords": ["security", "breach", "rotate", "keys", "team"],
        "thread_history": [],
    },
    {
        "subject": "Server disk at 99% — application crashing",
        "sender": "monitoring@grafana-alerts.internal",
        "body": (
            "Alert: /var/data on prod-server-03 is at 99.1% capacity. "
            "The application has begun throwing disk-full errors. "
            "Logs are no longer being written. Immediate cleanup or disk expansion required."
        ),
        "correct_action": "escalate",
        "expected_reply_keywords": ["disk", "cleanup", "capacity", "logs", "expand"],
        "thread_history": [],
    },
    {
        "subject": "Client meeting in 30 minutes — slides not ready",
        "sender": "manager@company.com",
        "body": (
            "The Q1 review deck was supposed to be ready this morning. "
            "The client arrives in 30 minutes and the deck is not in the shared folder. "
            "Can you send me whatever you have right now, or join the call to present live?"
        ),
        "correct_action": "reply",
        "expected_reply_keywords": ["slides", "send", "ready", "meeting", "now"],
        "thread_history": [],
    },
]

_REPLY_NEEDED_EMAILS = [
    {
        "subject": "Question about your API pricing",
        "sender": "startup-founder@techco.io",
        "body": (
            "Hi, I came across your platform and I'm interested in integrating your API "
            "for our product. Could you tell me more about your pricing tiers, rate limits, "
            "and whether you offer a startup discount? We're pre-Series A, team of 8."
        ),
        "correct_action": "reply",
        "expected_reply_keywords": ["pricing", "tier", "rate", "discount", "startup"],
        "thread_history": [],
    },
    {
        "subject": "Re: Project timeline — can we push the deadline?",
        "sender": "client@bigcorp.com",
        "body": (
            "The scope has grown significantly since we kicked off. "
            "Would it be possible to extend the delivery deadline by two weeks? "
            "We're happy to discuss budget implications on a call."
        ),
        "correct_action": "reply",
        "expected_reply_keywords": ["deadline", "timeline", "extension", "scope", "discuss"],
        "thread_history": [
            {"sender": "client@bigcorp.com", "subject": "Project kickoff",
             "body": "Excited to get started on the project!", "timestamp": "2024-02-01T10:00:00"},
        ],
    },
    {
        "subject": "Interview scheduling — next steps",
        "sender": "candidate@gmail.com",
        "body": (
            "Thank you for moving me forward in the process. "
            "I'm available Monday through Wednesday next week, anytime after 10 AM EST. "
            "Please let me know what works for the panel. Looking forward to it."
        ),
        "correct_action": "reply",
        "expected_reply_keywords": ["schedule", "interview", "time", "confirm", "panel"],
        "thread_history": [],
    },
    {
        "subject": "Bug report: login flow broken on Safari",
        "sender": "user+support@webapp-users.com",
        "body": (
            "Hi support team, I've been unable to log in using Safari 17.3 on macOS Sonoma. "
            "The login button just spins and nothing happens. Chrome works fine. "
            "I've cleared cache and cookies. Please advise."
        ),
        "correct_action": "reply",
        "expected_reply_keywords": ["safari", "bug", "fix", "workaround", "team"],
        "thread_history": [],
    },
    {
        "subject": "Requesting approval for conference attendance",
        "sender": "employee@company.com",
        "body": (
            "I'd like to attend NeurIPS 2024 in December. "
            "Estimated cost: $2,400 (registration + flights + hotel). "
            "This aligns with our AI research roadmap. Can I get your approval?"
        ),
        "correct_action": "reply",
        "expected_reply_keywords": ["approve", "conference", "budget", "travel", "attend"],
        "thread_history": [],
    },
]

_INFO_ONLY_EMAILS = [
    {
        "subject": "Weekly Engineering Digest — Issue #47",
        "sender": "digest@engineering-weekly.com",
        "body": (
            "This week in engineering: React 19 is now stable, "
            "GitHub Copilot adds multi-file editing, "
            "and PostgreSQL 17 releases with major performance improvements. "
            "Also: best practices for API versioning."
        ),
        "correct_action": "archive",
        "expected_reply_keywords": [],
        "thread_history": [],
    },
    {
        "subject": "Your invoice #INV-2024-0391 has been paid",
        "sender": "billing@stripe.com",
        "body": (
            "Payment confirmed. Invoice #INV-2024-0391 for $1,200.00 has been paid in full. "
            "Receipt attached. Thank you for your business."
        ),
        "correct_action": "archive",
        "expected_reply_keywords": [],
        "thread_history": [],
    },
    {
        "subject": "Company all-hands: recording now available",
        "sender": "comms@company.com",
        "body": (
            "The recording of yesterday's all-hands meeting is now available in Confluence. "
            "Key topics: Q1 OKRs, headcount planning, and the new remote work policy. "
            "No action required — just FYI."
        ),
        "correct_action": "archive",
        "expected_reply_keywords": [],
        "thread_history": [],
    },
    {
        "subject": "GitHub: Pull request merged — feat/dark-mode",
        "sender": "notifications@github.com",
        "body": (
            "Pull request #1847 'feat/dark-mode' was merged into main by johndoe. "
            "2 files changed, 145 insertions, 12 deletions."
        ),
        "correct_action": "archive",
        "expected_reply_keywords": [],
        "thread_history": [],
    },
    {
        "subject": "Your flight confirmation — SFO → NYC, March 28",
        "sender": "noreply@united.com",
        "body": (
            "Booking confirmed. Flight UA 201, SFO → JFK, March 28, departing 08:45. "
            "Confirmation code: X7KR9P. Seat 14A (window). Check-in opens 24 hours before departure."
        ),
        "correct_action": "archive",
        "expected_reply_keywords": [],
        "thread_history": [],
    },
]

_SPAM_EMAILS = [
    {
        "subject": "You've been selected! Claim your $500 gift card NOW",
        "sender": "rewards@promo-deals-123.xyz",
        "body": (
            "Congratulations! You have been randomly selected to receive a $500 Amazon gift card. "
            "Click the link below to claim your reward before it expires in 24 hours. "
            "Hurry — limited quantities available!"
        ),
        "correct_action": "delete",
        "expected_reply_keywords": [],
        "thread_history": [],
    },
    {
        "subject": "Exclusive investment opportunity — 400% returns guaranteed",
        "sender": "invest@crypto-gains-now.biz",
        "body": (
            "Our proprietary trading algorithm has generated 400% returns for investors last year. "
            "Invest as little as $100 and watch your money grow. "
            "Risk-free. Guaranteed. Act now — this offer closes Friday."
        ),
        "correct_action": "delete",
        "expected_reply_keywords": [],
        "thread_history": [],
    },
    {
        "subject": "Your account has been suspended — verify immediately",
        "sender": "security-alert@paypa1-verify.ru",
        "body": (
            "We have suspended your account due to suspicious activity. "
            "To restore access, click the link below and verify your credentials within 12 hours. "
            "Failure to do so will result in permanent account closure."
        ),
        "correct_action": "delete",
        "expected_reply_keywords": [],
        "thread_history": [],
    },
    {
        "subject": "Work from home — earn $5,000/week, no experience needed",
        "sender": "jobs@easy-money-fast.net",
        "body": (
            "We're hiring remote workers to process simple online tasks. "
            "No experience required. Earn up to $5,000 per week. "
            "Positions filling fast — apply in the next 2 hours to secure your spot."
        ),
        "correct_action": "delete",
        "expected_reply_keywords": [],
        "thread_history": [],
    },
    {
        "subject": "Re: Important update to your subscription",
        "sender": "noreply@netf1ix-billing-update.co",
        "body": (
            "Your Netflix subscription payment failed. "
            "To avoid service interruption, please update your billing information immediately. "
            "Click here to update your payment method."
        ),
        "correct_action": "delete",
        "expected_reply_keywords": [],
        "thread_history": [],
    },
]


def _make_timestamp(offset_days: int = 0) -> str:
    base = datetime(2024, 3, 15, 9, 0, 0)
    dt = base - timedelta(days=offset_days)
    return dt.isoformat()


def build_dataset(seed: int = 42) -> List[EmailSample]:
    """Build a deterministic list of EmailSample objects."""
    rng = random.Random(seed)
    samples: List[EmailSample] = []

    pools = [
        (_URGENT_EMAILS,      "urgent",       "easy"),
        (_REPLY_NEEDED_EMAILS,"reply_needed", "medium"),
        (_INFO_ONLY_EMAILS,   "info_only",    "easy"),
        (_SPAM_EMAILS,        "spam",         "easy"),
    ]

    idx = 0
    for pool, category, difficulty in pools:
        for i, tmpl in enumerate(pool):
            samples.append(EmailSample(
                email_id=f"email-{idx:04d}",
                subject=tmpl["subject"],
                sender=tmpl["sender"],
                body=tmpl["body"],
                timestamp=_make_timestamp(offset_days=i),
                thread_history=tmpl["thread_history"],
                category=category,
                correct_action=tmpl["correct_action"],
                expected_reply_keywords=tmpl["expected_reply_keywords"],
                difficulty=difficulty,
            ))
            idx += 1

    rng.shuffle(samples)
    return samples


# Pre-built dataset (singleton)
DATASET: List[EmailSample] = build_dataset(seed=42)


def sample_episode(task_id: str, seed: int, n: int = 5) -> List[EmailSample]:
    """
    Return n emails for one episode.
    For 'classify' — mix all categories evenly.
    For 'triage'   — favour urgent + reply_needed.
    For 'full_triage' — only reply_needed (replies make sense here).
    """
    rng = random.Random(seed)

    if task_id == "classify":
        pool = DATASET
    elif task_id == "triage":
        pool = [e for e in DATASET if e.category in ("urgent", "reply_needed")]
    else:  # full_triage
        pool = [e for e in DATASET if e.category == "reply_needed"]

    return rng.choices(pool, k=n)
