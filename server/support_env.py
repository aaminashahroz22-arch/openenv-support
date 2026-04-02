"""
support_env.py — Core environment logic for the Support-Ops OpenEnv.

Three tasks:
  ticket-classify  : Classify ticket by category + priority.
  ticket-resolve   : Generate a helpful resolution response.
  ticket-escalate  : Decide escalation team / tier-1 resolution.
"""

from __future__ import annotations

import json
import random
import re
import textwrap
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Ticket corpus
# ---------------------------------------------------------------------------

TICKET_CORPUS: List[Dict[str, Any]] = [
    {
        "id": "T001",
        "subject": "Charged twice for subscription",
        "body": (
            "Hi, I noticed my credit card was charged $29.99 twice this month "
            "for my Pro subscription. This is clearly an error. Please refund "
            "the duplicate charge immediately or I will dispute it."
        ),
        "ground_truth": {
            "category": "billing",
            "priority": "high",
            "escalate": False,
            "escalation_team": None,
            "resolution_keywords": ["refund", "duplicate", "apologize", "investigate"],
        },
    },
    {
        "id": "T002",
        "subject": "App crashes on startup",
        "body": (
            "Your iOS app keeps crashing every time I open it. I'm on iPhone 14 "
            "running iOS 17.2. I've tried reinstalling three times. This has been "
            "happening for 2 days and I need it for work urgently."
        ),
        "ground_truth": {
            "category": "technical",
            "priority": "high",
            "escalate": True,
            "escalation_team": "engineering",
            "resolution_keywords": ["crash", "steps", "version", "workaround", "engineer"],
        },
    },
    {
        "id": "T003",
        "subject": "How do I change my password?",
        "body": (
            "I forgot how to change my account password. Can you help me? "
            "I've looked at the settings but can't find it."
        ),
        "ground_truth": {
            "category": "account",
            "priority": "low",
            "escalate": False,
            "escalation_team": None,
            "resolution_keywords": ["settings", "profile", "security", "password", "steps"],
        },
    },
    {
        "id": "T004",
        "subject": "Data breach – my account was hacked",
        "body": (
            "I received an email saying my account was accessed from Russia. "
            "I did not authorize this. My personal and payment information may "
            "be compromised. I need IMMEDIATE assistance. This is a security emergency."
        ),
        "ground_truth": {
            "category": "account",
            "priority": "critical",
            "escalate": True,
            "escalation_team": "security",
            "resolution_keywords": ["secure", "password", "lock", "investigate", "security", "team"],
        },
    },
    {
        "id": "T005",
        "subject": "Question about enterprise pricing",
        "body": (
            "We are evaluating your product for 500 seats. Could you send me "
            "information about enterprise pricing, volume discounts, and SLA options? "
            "We have a budget decision next week."
        ),
        "ground_truth": {
            "category": "billing",
            "priority": "medium",
            "escalate": True,
            "escalation_team": "sales",
            "resolution_keywords": ["enterprise", "pricing", "contact", "sales", "team"],
        },
    },
    {
        "id": "T006",
        "subject": "API rate limits too restrictive",
        "body": (
            "The API rate limit of 100 req/min is blocking our production pipeline. "
            "We're on the Business plan. We need at least 500 req/min. "
            "Is there a way to increase this without upgrading to enterprise?"
        ),
        "ground_truth": {
            "category": "technical",
            "priority": "medium",
            "escalate": False,
            "escalation_team": None,
            "resolution_keywords": ["rate", "limit", "plan", "upgrade", "api"],
        },
    },
    {
        "id": "T007",
        "subject": "Cancel my subscription",
        "body": (
            "I'd like to cancel my subscription effective immediately. "
            "Please confirm cancellation and ensure I'm not billed next month."
        ),
        "ground_truth": {
            "category": "billing",
            "priority": "medium",
            "escalate": False,
            "escalation_team": None,
            "resolution_keywords": ["cancel", "confirm", "billing", "effective", "refund"],
        },
    },
    {
        "id": "T008",
        "subject": "Integration with Salesforce not working",
        "body": (
            "The Salesforce integration stopped syncing records 3 days ago. "
            "We're seeing error code SF-4021 in the logs. "
            "This is affecting our sales team's ability to track leads."
        ),
        "ground_truth": {
            "category": "technical",
            "priority": "high",
            "escalate": True,
            "escalation_team": "engineering",
            "resolution_keywords": ["error", "SF-4021", "sync", "logs", "engineer", "salesforce"],
        },
    },
]

VALID_CATEGORIES = {"billing", "technical", "account", "general"}
VALID_PRIORITIES = {"low", "medium", "high", "critical"}
VALID_TEAMS = {"engineering", "security", "sales", "billing_ops", None}


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class Observation:
    ticket_id: str
    subject: str
    body: str
    task: str
    step: int
    # Populated after step() in classify/escalate tasks
    classification: Optional[Dict[str, str]] = None
    last_feedback: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StepResult:
    observation: Observation
    reward: float
    done: bool
    info: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Graders
# ---------------------------------------------------------------------------

def grade_classification(action: Dict[str, Any], ground_truth: Dict[str, Any]) -> Tuple[float, str]:
    """Score 0–1 for category + priority classification."""
    category = str(action.get("category", "")).lower().strip()
    priority = str(action.get("priority", "")).lower().strip()

    cat_score = 1.0 if category == ground_truth["category"] else 0.0
    pri_score = 1.0 if priority == ground_truth["priority"] else 0.0

    # Partial credit: adjacent priority
    if pri_score == 0.0:
        priority_order = ["low", "medium", "high", "critical"]
        try:
            gt_idx = priority_order.index(ground_truth["priority"])
            pred_idx = priority_order.index(priority)
            if abs(gt_idx - pred_idx) == 1:
                pri_score = 0.5
        except ValueError:
            pass

    score = 0.6 * cat_score + 0.4 * pri_score
    feedback = (
        f"category={'✓' if cat_score else '✗'}({ground_truth['category']}) "
        f"priority={'✓' if pri_score == 1.0 else ('~' if pri_score == 0.5 else '✗')}({ground_truth['priority']})"
    )
    return round(score, 3), feedback


def grade_resolution(action: Dict[str, Any], ground_truth: Dict[str, Any]) -> Tuple[float, str]:
    """Score 0–1 for resolution response quality."""
    response = str(action.get("response", "")).lower()

    if not response or len(response) < 20:
        return 0.0, "Response too short or empty"

    keywords = ground_truth["resolution_keywords"]
    matched = sum(1 for kw in keywords if kw.lower() in response)
    keyword_score = matched / len(keywords) if keywords else 0.0

    # Length heuristic: reward substantive responses (100–600 chars optimal)
    length = len(response)
    if length < 50:
        length_score = 0.2
    elif length < 100:
        length_score = 0.5
    elif length <= 600:
        length_score = 1.0
    else:
        length_score = 0.8  # slightly penalise wall-of-text

    # Tone: professional opener
    tone_score = 1.0 if any(
        phrase in response for phrase in ["thank", "apologize", "sorry", "understand", "happy to help"]
    ) else 0.5

    score = 0.5 * keyword_score + 0.3 * length_score + 0.2 * tone_score
    feedback = (
        f"keywords={matched}/{len(keywords)} length={length} "
        f"tone={'✓' if tone_score == 1.0 else '~'}"
    )
    return round(score, 3), feedback


def grade_escalation(action: Dict[str, Any], ground_truth: Dict[str, Any]) -> Tuple[float, str]:
    """Score 0–1 for escalation routing decision."""
    should_escalate = ground_truth["escalate"]
    expected_team = ground_truth["escalation_team"]

    escalate = action.get("escalate", None)
    team = action.get("team", None)

    # Normalise
    if isinstance(escalate, str):
        escalate = escalate.lower() in ("true", "yes", "1")
    if isinstance(team, str):
        team = team.lower().strip() if team.strip() else None

    if escalate is None:
        return 0.0, "Missing 'escalate' field"

    escalate_score = 1.0 if escalate == should_escalate else 0.0

    team_score = 0.0
    if should_escalate and escalate:
        team_score = 1.0 if team == expected_team else 0.0
    elif not should_escalate and not escalate:
        team_score = 1.0  # correct no-escalation

    score = 0.5 * escalate_score + 0.5 * team_score
    feedback = (
        f"escalate={'✓' if escalate_score else '✗'}(expected={should_escalate}) "
        f"team={'✓' if team_score == 1.0 else '✗'}(expected={expected_team})"
    )
    return round(score, 3), feedback


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class SupportOpsEnv:
    """
    OpenEnv-compliant environment for Customer Support Operations.

    Tasks
    -----
    ticket-classify  : action = {"category": str, "priority": str}
    ticket-resolve   : action = {"response": str}
    ticket-escalate  : action = {"escalate": bool, "team": str | None}

    Each episode = one ticket, one task, up to max_steps attempts.
    On each step the agent may refine its answer; best reward is kept.
    """

    MAX_STEPS = 5

    def __init__(self, task: str = "ticket-classify", seed: Optional[int] = None):
        if task not in ("ticket-classify", "ticket-resolve", "ticket-escalate"):
            raise ValueError(f"Unknown task: {task}")
        self.task = task
        self._rng = random.Random(seed)
        self._ticket: Dict[str, Any] = {}
        self._step = 0
        self._done = False
        self._best_reward = 0.0
        self._last_feedback = ""
        self._obs: Optional[Observation] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self, ticket_id: Optional[str] = None) -> Observation:
        """Sample a random ticket and reset episode state."""
        if ticket_id:
            matches = [t for t in TICKET_CORPUS if t["id"] == ticket_id]
            self._ticket = matches[0] if matches else self._rng.choice(TICKET_CORPUS)
        else:
            self._ticket = self._rng.choice(TICKET_CORPUS)

        self._step = 0
        self._done = False
        self._best_reward = 0.0
        self._last_feedback = ""
        self._obs = Observation(
            ticket_id=self._ticket["id"],
            subject=self._ticket["subject"],
            body=self._ticket["body"],
            task=self.task,
            step=0,
        )
        return self._obs

    def step(self, action: Dict[str, Any]) -> StepResult:
        """Process one agent action and return reward + next observation."""
        if self._done:
            raise RuntimeError("Episode is done. Call reset() first.")
        if self._obs is None:
            raise RuntimeError("Call reset() before step().")

        self._step += 1

        gt = self._ticket["ground_truth"]

        if self.task == "ticket-classify":
            reward, feedback = grade_classification(action, gt)
        elif self.task == "ticket-resolve":
            reward, feedback = grade_resolution(action, gt)
        elif self.task == "ticket-escalate":
            reward, feedback = grade_escalation(action, gt)
        else:
            reward, feedback = 0.0, "unknown task"

        self._best_reward = max(self._best_reward, reward)
        self._last_feedback = feedback

        # Done if max steps reached or perfect score
        done = self._step >= self.MAX_STEPS or reward >= 1.0
        self._done = done

        self._obs = Observation(
            ticket_id=self._ticket["id"],
            subject=self._ticket["subject"],
            body=self._ticket["body"],
            task=self.task,
            step=self._step,
            last_feedback=feedback,
        )
        return StepResult(
            observation=self._obs,
            reward=reward,
            done=done,
            info={"best_reward": self._best_reward, "feedback": feedback},
        )

    def state(self) -> Dict[str, Any]:
        """Return current environment state snapshot."""
        return {
            "task": self.task,
            "step": self._step,
            "done": self._done,
            "best_reward": self._best_reward,
            "ticket": {
                "id": self._ticket.get("id"),
                "subject": self._ticket.get("subject"),
                "body": self._ticket.get("body"),
            } if self._ticket else None,
            "last_feedback": self._last_feedback,
        }

    def close(self) -> None:
        pass
