"""
inference.py — Baseline inference script for Support-Ops OpenEnv
=================================================================

Mandatory environment variables:
    API_BASE_URL      LLM endpoint  (default: HuggingFace router)
    MODEL_NAME        Model id      (default: Qwen/Qwen2.5-72B-Instruct)
    HF_TOKEN / API_KEY  Auth token
    SUPPORT_OPS_URL   OpenEnv server URL (default: http://localhost:7860)

Stdout format (strict):
    [START] task=<task> env=support-ops model=<model>
    [STEP]  step=<n> action=<str> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...>

Runs all three tasks: ticket-classify, ticket-resolve, ticket-escalate.
"""

import json
import os
import textwrap
from typing import Any, Dict, List, Optional

import requests
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_KEY = (
    os.getenv("HF_TOKEN")
    or os.getenv("OPENAI_API_KEY")
    or os.getenv("API_KEY", "")
)
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
ENV_URL = os.getenv("SUPPORT_OPS_URL", "http://localhost:7860").rstrip("/")

BENCHMARK = "support-ops"
MAX_STEPS = 5
TEMPERATURE = 0.2
MAX_TOKENS = 512
SUCCESS_SCORE_THRESHOLD = 0.5


# ---------------------------------------------------------------------------
# Logging helpers (strict OpenEnv format)
# ---------------------------------------------------------------------------

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    # Sanitise action: single line, no newlines
    action_clean = action.replace("\n", " ").replace("\r", "")
    print(
        f"[STEP] step={step} action={action_clean} reward={reward:.2f} "
        f"done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} "
        f"score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Environment HTTP client
# ---------------------------------------------------------------------------

def env_reset(task: str, seed: int = 42) -> Dict[str, Any]:
    resp = requests.post(
        f"{ENV_URL}/reset",
        json={"task": task, "seed": seed},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def env_step(action: Dict[str, Any]) -> Dict[str, Any]:
    resp = requests.post(
        f"{ENV_URL}/step",
        json={"action": action},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------

CLASSIFY_SYSTEM = textwrap.dedent("""
    You are a support ticket classifier. Given a ticket, respond with ONLY a JSON object:
    {"category": "<billing|technical|account|general>", "priority": "<low|medium|high|critical>"}
    No explanation, no markdown fences — raw JSON only.
""").strip()

RESOLVE_SYSTEM = textwrap.dedent("""
    You are a professional customer support agent. Write a helpful, empathetic resolution
    response to the support ticket. Be concise (100-300 words). Start with a polite acknowledgement.
    Respond with ONLY a JSON object: {"response": "<your reply>"}
    No explanation, no markdown fences — raw JSON only.
""").strip()

ESCALATE_SYSTEM = textwrap.dedent("""
    You are a support triage specialist. Decide whether to escalate a ticket or resolve at tier-1.
    Escalation teams available: engineering, security, sales, billing_ops.
    Respond with ONLY a JSON object:
    {"escalate": true/false, "team": "<team_name or null>"}
    Set team=null if escalate=false. No explanation, no markdown fences — raw JSON only.
""").strip()


def build_user_prompt(task: str, obs: Dict[str, Any]) -> str:
    ticket_block = (
        f"Subject: {obs['observation']['subject']}\n"
        f"Body:\n{obs['observation']['body']}"
    )
    feedback = obs["observation"].get("last_feedback")
    fb_block = f"\nPrevious attempt feedback: {feedback}" if feedback else ""
    return f"{ticket_block}{fb_block}\n\nYour answer:"


def get_action(client: OpenAI, task: str, obs: Dict[str, Any]) -> Dict[str, Any]:
    system = {
        "ticket-classify": CLASSIFY_SYSTEM,
        "ticket-resolve": RESOLVE_SYSTEM,
        "ticket-escalate": ESCALATE_SYSTEM,
    }[task]

    user_prompt = build_user_prompt(task, obs)

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        raw = (completion.choices[0].message.content or "").strip()
        # Strip markdown fences if present
        raw = raw.strip("` \n")
        if raw.startswith("json"):
            raw = raw[4:].strip()
        return json.loads(raw)
    except Exception as exc:
        print(f"[DEBUG] LLM call failed: {exc}", flush=True)
        # Fallback defaults
        fallbacks = {
            "ticket-classify": {"category": "general", "priority": "medium"},
            "ticket-resolve": {"response": "Thank you for contacting support. We will investigate and get back to you shortly."},
            "ticket-escalate": {"escalate": False, "team": None},
        }
        return fallbacks[task]


# ---------------------------------------------------------------------------
# Single episode runner
# ---------------------------------------------------------------------------

def run_episode(client: OpenAI, task: str, seed: int = 42) -> None:
    log_start(task=task, env=BENCHMARK, model=MODEL_NAME)

    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    try:
        obs = env_reset(task=task, seed=seed)
        done = False

        for step_n in range(1, MAX_STEPS + 1):
            if done:
                break

            action = get_action(client, task, obs)
            action_str = json.dumps(action, ensure_ascii=False)

            error: Optional[str] = None
            try:
                result = env_step(action)
                reward = float(result["reward"])
                done = bool(result["done"])
                obs = result  # next obs embedded in result
            except Exception as exc:
                reward = 0.0
                done = True
                error = str(exc)[:120]

            rewards.append(reward)
            steps_taken = step_n
            log_step(step=step_n, action=action_str, reward=reward, done=done, error=error)

            if done:
                break

        score = sum(rewards) / len(rewards) if rewards else 0.0
        score = min(max(score, 0.0), 1.0)
        success = score >= SUCCESS_SCORE_THRESHOLD

    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


# ---------------------------------------------------------------------------
# Main — run all three tasks
# ---------------------------------------------------------------------------

def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    tasks = ["ticket-classify", "ticket-resolve", "ticket-escalate"]
    for idx, task in enumerate(tasks):
        run_episode(client, task=task, seed=42 + idx)
        print("", flush=True)  # blank line between episodes


if __name__ == "__main__":
    main()
