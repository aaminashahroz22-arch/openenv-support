"""
tests/test_env.py — Unit & integration tests for Support-Ops OpenEnv.

Tests
-----
1. Grader unit tests (classify, resolve, escalate)
2. Episode lifecycle (reset → step → done)
3. All 3 tasks complete without error
4. Reward scores are always in [0.0, 1.0]
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))

import pytest
from support_env import (
    SupportOpsEnv,
    grade_classification,
    grade_resolution,
    grade_escalation,
    TICKET_CORPUS,
)

# ---------------------------------------------------------------------------
# Grader unit tests
# ---------------------------------------------------------------------------

class TestGradeClassification:
    def test_perfect_score(self):
        gt = {"category": "billing", "priority": "high"}
        score, _ = grade_classification({"category": "billing", "priority": "high"}, gt)
        assert score == 1.0

    def test_wrong_category(self):
        gt = {"category": "billing", "priority": "high"}
        score, _ = grade_classification({"category": "technical", "priority": "high"}, gt)
        assert score < 1.0
        assert score >= 0.0

    def test_adjacent_priority_partial_credit(self):
        gt = {"category": "billing", "priority": "high"}
        score, _ = grade_classification({"category": "billing", "priority": "medium"}, gt)
        # category correct (0.6) + partial priority (0.2) = 0.8
        assert 0.5 <= score < 1.0

    def test_completely_wrong(self):
        gt = {"category": "billing", "priority": "critical"}
        score, _ = grade_classification({"category": "general", "priority": "low"}, gt)
        assert score == 0.0

    def test_score_in_range(self):
        gt = {"category": "technical", "priority": "medium"}
        score, _ = grade_classification({"category": "account", "priority": "high"}, gt)
        assert 0.0 <= score <= 1.0


class TestGradeResolution:
    def test_good_response(self):
        gt = {"resolution_keywords": ["refund", "duplicate", "apologize", "investigate"]}
        action = {
            "response": (
                "Thank you for reaching out. I sincerely apologize for the duplicate charge. "
                "We will investigate this immediately and process your refund within 3 business days."
            )
        }
        score, _ = grade_resolution(action, gt)
        assert score >= 0.5

    def test_empty_response(self):
        gt = {"resolution_keywords": ["refund"]}
        score, _ = grade_resolution({"response": ""}, gt)
        assert score == 0.0

    def test_short_response_low_score(self):
        gt = {"resolution_keywords": ["refund", "billing"]}
        score, _ = grade_resolution({"response": "OK done"}, gt)
        assert score < 0.4

    def test_score_in_range(self):
        gt = {"resolution_keywords": ["cancel", "confirm"]}
        score, _ = grade_resolution({"response": "We have cancelled your subscription."}, gt)
        assert 0.0 <= score <= 1.0


class TestGradeEscalation:
    def test_correct_escalation(self):
        gt = {"escalate": True, "escalation_team": "engineering"}
        score, _ = grade_escalation({"escalate": True, "team": "engineering"}, gt)
        assert score == 1.0

    def test_correct_no_escalation(self):
        gt = {"escalate": False, "escalation_team": None}
        score, _ = grade_escalation({"escalate": False, "team": None}, gt)
        assert score == 1.0

    def test_wrong_escalate_decision(self):
        gt = {"escalate": True, "escalation_team": "security"}
        score, _ = grade_escalation({"escalate": False, "team": None}, gt)
        assert score == 0.0

    def test_right_decision_wrong_team(self):
        gt = {"escalate": True, "escalation_team": "security"}
        score, _ = grade_escalation({"escalate": True, "team": "sales"}, gt)
        assert score == 0.5

    def test_string_true_normalisation(self):
        gt = {"escalate": True, "escalation_team": "engineering"}
        score, _ = grade_escalation({"escalate": "true", "team": "engineering"}, gt)
        assert score == 1.0

    def test_missing_escalate_field(self):
        gt = {"escalate": True, "escalation_team": "engineering"}
        score, _ = grade_escalation({"team": "engineering"}, gt)
        assert score == 0.0


# ---------------------------------------------------------------------------
# Environment lifecycle tests
# ---------------------------------------------------------------------------

class TestEnvLifecycle:
    def test_reset_returns_observation(self):
        env = SupportOpsEnv(task="ticket-classify", seed=0)
        obs = env.reset()
        assert obs.ticket_id is not None
        assert obs.subject
        assert obs.body
        assert obs.task == "ticket-classify"
        assert obs.step == 0

    def test_step_without_reset_raises(self):
        env = SupportOpsEnv(task="ticket-classify")
        with pytest.raises(RuntimeError):
            env.step({"category": "billing", "priority": "high"})

    def test_step_increments_counter(self):
        env = SupportOpsEnv(task="ticket-classify", seed=1)
        env.reset()
        result = env.step({"category": "billing", "priority": "high"})
        assert result.observation.step == 1

    def test_max_steps_terminates(self):
        env = SupportOpsEnv(task="ticket-resolve", seed=2)
        env.reset()
        done = False
        for _ in range(SupportOpsEnv.MAX_STEPS):
            result = env.step({"response": "Hello"})
            done = result.done
        assert done

    def test_perfect_score_terminates_early(self):
        env = SupportOpsEnv(task="ticket-classify", seed=3)
        env.reset()
        # Force-match known ticket
        env._ticket = TICKET_CORPUS[0]  # billing / high
        result = env.step({"category": "billing", "priority": "high"})
        assert result.reward == 1.0
        assert result.done

    def test_state_after_reset(self):
        env = SupportOpsEnv(task="ticket-escalate", seed=4)
        env.reset()
        state = env.state()
        assert state["task"] == "ticket-escalate"
        assert state["step"] == 0
        assert not state["done"]

    def test_rewards_always_in_range(self):
        for task in ("ticket-classify", "ticket-resolve", "ticket-escalate"):
            env = SupportOpsEnv(task=task, seed=99)
            env.reset()
            for _ in range(3):
                if task == "ticket-classify":
                    action = {"category": "general", "priority": "medium"}
                elif task == "ticket-resolve":
                    action = {"response": "Thank you for contacting us."}
                else:
                    action = {"escalate": False, "team": None}
                result = env.step(action)
                assert 0.0 <= result.reward <= 1.0, f"Reward {result.reward} out of [0,1] for task {task}"
                if result.done:
                    break


# ---------------------------------------------------------------------------
# All 3 tasks: full episode with a reasonable agent
# ---------------------------------------------------------------------------

class TestAllTasksRunToCompletion:
    def _run_task(self, task: str) -> List[float]:
        env = SupportOpsEnv(task=task, seed=7)
        env.reset()
        rewards = []
        for _ in range(SupportOpsEnv.MAX_STEPS):
            if task == "ticket-classify":
                action = {"category": "billing", "priority": "high"}
            elif task == "ticket-resolve":
                action = {
                    "response": (
                        "Thank you for contacting us. I apologize for any inconvenience. "
                        "We will investigate this issue and resolve it as quickly as possible. "
                        "Please allow 1-2 business days for our team to follow up."
                    )
                }
            else:
                action = {"escalate": True, "team": "engineering"}
            result = env.step(action)
            rewards.append(result.reward)
            if result.done:
                break
        return rewards

    def test_classify_completes(self):
        rewards = self._run_task("ticket-classify")
        assert len(rewards) >= 1
        assert all(0.0 <= r <= 1.0 for r in rewards)

    def test_resolve_completes(self):
        rewards = self._run_task("ticket-resolve")
        assert len(rewards) >= 1
        assert all(0.0 <= r <= 1.0 for r in rewards)

    def test_escalate_completes(self):
        rewards = self._run_task("ticket-escalate")
        assert len(rewards) >= 1
        assert all(0.0 <= r <= 1.0 for r in rewards)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
