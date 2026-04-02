---
title: Support-Ops OpenEnv
emoji: 🎫
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
---


# Support-Ops OpenEnv

A **customer support operations** benchmark environment built to the [OpenEnv](https://github.com/openenv) specification. An AI agent processes support tickets across three progressively harder tasks.

## Motivation

Customer support operations are a real-world workflow used by businesses every day.
Agents must classify issues correctly, write professional responses, and decide when escalation is needed.

This environment benchmarks practical AI behavior on realistic support tickets, focusing on:
- ticket classification
- customer-facing resolution writing
- escalation routing

It is designed as a meaningful real-world OpenEnv benchmark rather than a toy task.

## Tasks

| Task | Description | Action Schema |
|------|-------------|---------------|
| `ticket-classify` | Classify a ticket by **category** and **priority** | `{"category": str, "priority": str}` |
| `ticket-resolve` | Write a professional **resolution response** | `{"response": str}` |
| `ticket-escalate` | Decide **escalation routing** (team or tier-1) | `{"escalate": bool, "team": str\|null}` |

### Categories: `billing` · `technical` · `account` · `general`
### Priorities: `low` · `medium` · `high` · `critical`
### Escalation Teams: `engineering` · `security` · `sales` · `billing_ops`

## Action Space

The agent must output a JSON action depending on the task:

- `ticket-classify` → `{"category": str, "priority": str}`
- `ticket-resolve` → `{"response": str}`
- `ticket-escalate` → `{"escalate": bool, "team": str | null}`

## API

```
POST /reset   {"task": "ticket-classify", "seed": 42}
POST /step    {"action": {"category": "billing", "priority": "high"}}
GET  /state
GET  /health
```

## Reward Functions

**ticket-classify** — `0.6 × category_correct + 0.4 × priority_correct` (adjacent priority = 0.5 partial credit)

**ticket-resolve** — `0.5 × keyword_coverage + 0.3 × length_score + 0.2 × tone_score`

**ticket-escalate** — `0.5 × escalate_correct + 0.5 × team_correct`

All rewards are in **[0.0, 1.0]**.

## Quick Start

```bash
# Reset an episode
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"task": "ticket-classify", "seed": 42}'

# Submit an action
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{"action": {"category": "billing", "priority": "high"}}'
```

## Running Inference

```bash
export API_BASE_URL="https://router.huggingface.co/v1"
export MODEL_NAME="Qwen/Qwen2.5-72B-Instruct"
export HF_TOKEN="hf_..."
export SUPPORT_OPS_URL="http://localhost:7860"

python inference.py
```

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

## Repository Structure

```
├── openenv.yaml          # OpenEnv spec
├── Dockerfile            # Container definition
├── inference.py          # Baseline agent script
├── server/
│   ├── app.py            # FastAPI server
│   ├── support_env.py    # Environment core + graders
│   └── requirements.txt
└── tests/
    └── test_env.py       # Unit + integration tests
```
## Baseline Results

Running `inference.py` with:

- `MODEL_NAME = Qwen/Qwen2.5-72B-Instruct`

produced the following baseline scores:

- `ticket-classify`: **1.00**
- `ticket-resolve`: **0.80**
- `ticket-escalate`: **1.00**

These results show strong performance on classification and escalation, with solid resolution quality.

## Difficulty Levels

- **Easy**: ticket-classify — structured prediction task
- **Medium**: ticket-escalate — decision-making with context
- **Hard**: ticket-resolve — natural language generation with quality constraints

## Observation Space

Each observation contains:

- `ticket_id`: unique ticket identifier
- `subject`: ticket subject line
- `body`: ticket message body
- `task`: current task name
- `step`: current step count
- `last_feedback`: feedback from the previous action, if any