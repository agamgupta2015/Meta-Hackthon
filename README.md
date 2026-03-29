# 📬 Email Triage Environment

An **OpenEnv-compliant reinforcement learning environment** that simulates one of the most universal real-world knowledge-work tasks: **triaging an email inbox**.

Agents must read emails, classify their urgency, choose the right action, and (in the hardest task) draft a professional reply — all scored with deterministic, partial-credit graders.

---

## Why Email Triage?

Every knowledge worker triages email. A well-trained agent could:
- Route support tickets without human intervention
- Automatically escalate P0 incidents to on-call engineers
- Draft first-pass replies to common customer questions
- Filter spam before it reaches human inboxes

Unlike toy environments, email triage has **real deployment value**.

---

## Quick Start

### 1. Clone and install

```bash
git clone https://huggingface.co/spaces/your-username/email-triage-env
cd email-triage-env
pip install -r requirements.txt
```

### 2. Start the server

```bash
uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Interact

```python
from client import EmailTriageEnvHTTP
from models import EmailAction

env = EmailTriageEnvHTTP(base_url="http://localhost:8000")

obs = env.reset(task_id="triage")
print(obs.subject)      # "URGENT: Production database is down"
print(obs.instructions) # task instructions shown to agent

action = EmailAction(category="urgent", action="escalate")
obs = env.step(action)
print(obs.reward)       # 1.0
```

### 4. Run Docker

```bash
docker build -t email-triage-env .
docker run -d -p 8000:7860 email-triage-env
curl http://localhost:8000/health   # {"status": "healthy"}
```

---

## Environment Overview

Each **episode** presents the agent with **5 emails** drawn from a fixed dataset of synthetic but realistic messages. The agent processes one email per step.

### Episode Flow

```
reset(task_id) → Observation (email #1)
     ↓
step(action)   → Observation (email #2) + reward for step 1
     ↓
step(action)   → Observation (email #3) + reward for step 2
     ↓
     ...
step(action)   → Observation (done=True) + reward for step 5
```

**Final episode score** = mean reward across all 5 steps.

---

## Action Space

| Field | Type | Values | Required |
|-------|------|--------|----------|
| `category` | string | `urgent` \| `reply_needed` \| `info_only` \| `spam` | Always |
| `action` | string | `reply` \| `archive` \| `escalate` \| `delete` | Tasks 2 & 3 |
| `reply_body` | string | Free text (50–300 words ideal) | Task 3 only |

**Category definitions:**
- `urgent` — needs immediate attention (P0 incidents, legal deadlines, security breaches)
- `reply_needed` — requires a substantive response (questions, requests, scheduling)
- `info_only` — no action needed (newsletters, receipts, FYI notifications)
- `spam` — promotional, phishing, or irrelevant

**Action definitions:**
- `reply` — write a response to the sender
- `archive` — save for reference, no response needed
- `escalate` — forward to manager or specialist immediately
- `delete` — remove entirely (spam / irrelevant)

---

## Observation Space

```python
@dataclass
class EmailObservation:
    email_id:       str           # unique ID for this email
    subject:        str           # email subject line
    sender:         str           # sender name + address
    body:           str           # full email body
    timestamp:      str           # ISO-8601 timestamp
    thread_history: List[dict]    # prior emails in thread
    task_id:        str           # active task ID
    instructions:   str           # natural-language task instructions
    step:           int           # current step (0-based)
    done:           bool          # True when episode is complete
    reward:         float | None  # reward for previous step (None on first)
    metadata:       dict          # extra info (e.g. final_score on done)
```

---

## Tasks

### Task 1: Classify (`classify`) — Easy

**Objective:** Label each email's category.

**Input:** Email subject, sender, body, thread history.

**Expected output:**
```json
{"category": "urgent"}
```

**Reward function:**
```
reward = 1.0 if category is correct, else 0.0
```

**Expected difficulty:** Easy. A capable LLM should score 0.80+.

---

### Task 2: Triage (`triage`) — Medium

**Objective:** Classify the email AND choose the correct action.

**Expected output:**
```json
{"category": "urgent", "action": "escalate"}
```

**Reward function:**
```
reward = 0.5 × category_score + 0.5 × action_score

category_score: 1.0 (exact match), 0.0 (wrong)
action_score:   1.0 (exact match), 0.5 (adjacent: escalate↔reply, archive↔delete), 0.0 (wrong)
```

**Expected difficulty:** Medium. Requires understanding action semantics. Baseline: 0.65+.

---

### Task 3: Full Triage (`full_triage`) — Hard

**Objective:** Classify, choose action, AND draft a professional reply.

**Expected output:**
```json
{
  "category": "reply_needed",
  "action": "reply",
  "reply_body": "Dear Sarah, thank you for reaching out about the API pricing..."
}
```

**Reward function:**
```
reward = 0.35 × category_score
       + 0.25 × action_score
       + 0.40 × reply_quality

reply_quality = 0.60 × keyword_recall + 0.40 × length_adequacy

keyword_recall:  fraction of expected keywords present in reply_body
length_adequacy: 0.0 (<10 words), scales to 0.4 (50–300 words), penalised above 300
```

**Expected difficulty:** Hard. Requires coherent long-form generation. Baseline: 0.45+.

---

## API Reference

### HTTP Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness check → `{"status": "healthy"}` |
| `POST` | `/reset` | Start episode → EmailObservation |
| `POST` | `/step` | Execute action → EmailObservation |
| `GET` | `/state` | Episode metadata → EmailState |
| `GET` | `/docs` | Interactive OpenAPI docs |

### POST `/reset`

```json
{"task_id": "triage", "seed": 42}
```

### POST `/step`

```json
{
  "category": "urgent",
  "action": "escalate",
  "reply_body": ""
}
```

### WebSocket `/ws`

Preferred for multi-step interaction (lower latency, persistent session):

```python
# Each connection gets its own isolated environment instance
{"type": "reset", "task_id": "full_triage"}
{"type": "step", "category": "reply_needed", "action": "reply", "reply_body": "..."}
{"type": "state"}
```

---

## Baseline Scores

Run the baseline inference script yourself:

```bash
export API_BASE_URL=https://api.openai.com/v1
export MODEL_NAME=gpt-4o-mini
export OPENAI_API_KEY=sk-...
export ENV_BASE_URL=http://localhost:8000

python inference.py
```

| Model | classify | triage | full_triage | Overall |
|-------|----------|--------|-------------|---------|
| GPT-4o-mini | 0.80 | 0.68 | 0.51 | 0.66 |
| Random baseline | 0.25 | 0.13 | 0.05 | 0.14 |

Scores written to `baseline_scores.json`.

---

## Deployment

### Local (development)

```bash
uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload
```

### Docker

```bash
docker build -t email-triage-env .
docker run -d -p 8000:7860 \
    -e WORKERS=4 \
    email-triage-env
```

### Hugging Face Spaces

```bash
# Push to your HF namespace
git push https://huggingface.co/spaces/your-username/email-triage-env main
```

Configure via Space Settings → Variables:
- `WORKERS=2` (free tier) or `4` (CPU upgrade)
- `PORT=7860` (required by HF Spaces)

---

## Project Structure

```
email-triage-env/
├── models.py                  # Typed dataclasses: EmailAction, EmailObservation, EmailState
├── client.py                  # Async + sync HTTP/WebSocket client
├── inference.py               # Baseline inference script (OpenAI client)
├── openenv.yaml               # OpenEnv manifest
├── requirements.txt
├── pyproject.toml
├── Dockerfile
├── README.md
└── server/
    ├── __init__.py
    ├── app.py                 # FastAPI server (HTTP + WebSocket)
    ├── environment.py         # Core environment logic
    ├── email_dataset.py       # Synthetic email dataset (20 emails, 4 categories)
    └── graders.py             # Deterministic graders for all 3 tasks
```

---

## License

MIT
