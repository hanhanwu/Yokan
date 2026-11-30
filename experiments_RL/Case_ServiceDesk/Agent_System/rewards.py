"""Offline reward candidates. Never passed to the fixed investigator.

Provider-error episodes are censored, not assigned an investigation reward.
Dense credit is deliberately naive to expose repeated-verification incentives.
"""

REWARD_NAMES = ("current", "success_only", "gated_cost", "dense_naive", "gated_cost_v2")


def reward_v2(action_cost, completed_calls, terminal=False, success=False):
    """Undiscounted controller-step reward; provider censoring belongs to caller."""
    return ((4.0 if success else -1.0) if terminal else 0.0) - .05 * action_cost - .02 * completed_calls


def score_episode(episode):
    m = episode["metrics"]
    if m["termination"] == "provider_error":
        return dict.fromkeys(REWARD_NAMES)
    trajectory = episode["trajectory"]
    diagnosis = float(m["diagnosis_correct"] is True and m["evidence_supplied"])
    verified = float(m["repair_verified"])
    success = float(m["success"])
    cost = m["action_cost"]
    # Fixed-policy returns are descriptive; rescoring does not change decisions.
    return {
        "current": sum(step["reward"] for step in trajectory),
        "success_only": 4 * success - (1 - success),
        "gated_cost": (4 * success - (1 - success) - .05 * cost
                       - .02 * m["completed_calls"] - .05 * m["invalid_replies"]),
        "dense_naive": (diagnosis + 3 * verified - .05 * cost + sum(
            float(step["observation"].get("result", {}).get("passed", False))
            for step in trajectory if step["action"]["tool"] == "verify")),
        # Engineering constrains formatting; retain call cost and monitor invalid
        # replies without a separate protocol bonus/penalty in the objective.
        "gated_cost_v2": reward_v2(cost, m["completed_calls"], terminal=True, success=bool(success)),
    }
