"""Prepared small RL controller + fixed LLM. No training or API calls on import.

The controller sees coarse public progress only. The LLM interprets raw evidence
and remains solely responsible for selecting repairs and submitting diagnoses.
Tabular Q-learning is a transparent pilot, not a claim of a Markov abstraction or
convergence for this partially observed, history-dependent LLM system.
"""

from copy import deepcopy
import json
import math
from pathlib import Path
import random
import time

from .environment import ARTIFACTS, COSTS
from .llm_investigator import ProviderError, SYSTEM_PROMPT, parse_decision
from .rewards import reward_v2


CHOICES = ("ask_llm", *("inspect_" + name for name in ARTIFACTS), "reproduce", "verify")
FEATURES = ("budget_bucket", "inspected_artifacts", "verification", "repair_seen",
            "last_tool", "call_bucket", "decision_bucket", "ticket_status", "requested_role", "approved")
DIRECT_ACTIONS = {"inspect_" + name: {"tool": "inspect", "artifact": name} for name in ARTIFACTS}
DIRECT_ACTIONS.update({name: {"tool": name} for name in ("reproduce", "verify")})


class PublicProgress:
    """Build controller inputs only from reset data and public action feedback."""

    def __init__(self, initial):
        self.remaining = initial["budget_remaining"]
        self.ticket_status = initial["ticket"]["status"]
        self.role = initial["request"]["role"]
        self.approved = bool(initial["request"]["approved"])
        self.inspected = 0
        self.verification = "none"
        self.repair_seen = False
        self.last_tool = "none"
        self.calls = 0
        self.decisions = 0

    def features(self):
        # No injected labels, scenario names, seed, IDs, or mechanism detectors.
        return (min(self.remaining // 4, 6), self.inspected, self.verification,
                self.repair_seen, self.last_tool, min(self.calls // 3, 4),
                min(self.decisions // 8, 5), self.ticket_status, self.role, self.approved)

    def available(self, max_calls):
        choices = ["ask_llm"] if self.calls < max_calls else []
        choices += [name for name, action in DIRECT_ACTIONS.items()
                    if COSTS[action["tool"]] <= self.remaining]
        return choices

    def observe(self, action, observation):
        self.remaining = observation["budget_remaining"]
        self.last_tool = action["tool"]
        if action["tool"] == "inspect":
            self.inspected |= 1 << ARTIFACTS.index(action["artifact"])
        elif action["tool"] == "repair":
            self.repair_seen = True
            self.verification = "none"
        elif action["tool"] == "verify" and "result" in observation:
            self.verification = "passed" if observation["result"]["passed"] else "failed"
        elif action["tool"] == "reproduce" and "result" in observation:
            self.ticket_status = observation["result"]["ticket"]["status"]


class TabularController:
    """Q-learning with a fixed zero prior; unseen/tied greedy states ask the LLM.

    Selection never updates parameters. Learning consumes an already completed
    training episode, so provider-interrupted episodes can be discarded in full.
    """

    def __init__(self, seed=0, alpha=.2, gamma=1.0):
        if not 0 < alpha <= 1 or gamma != 1.0:
            raise ValueError("Pilot requires 0 < alpha <= 1 and gamma=1 for reward-v2 parity")
        self.seed, self.alpha, self.gamma = seed, alpha, gamma
        self.rng = random.Random(seed)
        self.q = {}
        self.updates = 0
        self.training_episodes = 0

    @staticmethod
    def key(features):
        return json.dumps(list(features), separators=(",", ":"))

    def values(self, features):
        return self.q.get(self.key(features), [0.0] * len(CHOICES))

    def select(self, features, available, epsilon=0):
        if not available or not 0 <= epsilon <= 1:
            raise ValueError("Need available choices and epsilon in [0, 1]")
        if epsilon > 0 and self.rng.random() < epsilon:
            return self.rng.choice(available)
        values = self.values(features)
        best = max(values[CHOICES.index(choice)] for choice in available)
        tied = [choice for choice in available if values[CHOICES.index(choice)] == best]
        return "ask_llm" if "ask_llm" in tied else tied[0]

    def learn_episode(self, detail):
        """One backward TD sweep, only after a completed training episode.

        The experiment harness must separately enforce the training-only split.
        No fault metadata is consumed here. This method is not run by prepare.
        """
        if detail["outcome"]["termination"] == "provider_error":
            return False
        transitions = detail["controller_steps"]
        if not transitions or not transitions[-1]["done"]:
            raise ValueError("Learning requires a complete episode")
        for step in reversed(transitions):
            if step["reward_v2"] is None:
                raise ValueError("Censored transitions cannot train a policy")
            key = self.key(step["state"])
            values = self.q.setdefault(key, [0.0] * len(CHOICES))
            index = CHOICES.index(step["choice"])
            continuation = 0.0 if step["done"] else max(
                self.values(step["next_state"])[CHOICES.index(choice)] for choice in step["available_next"])
            values[index] += self.alpha * (step["reward_v2"] + self.gamma * continuation - values[index])
            self.updates += 1
        self.training_episodes += 1
        return True

    def checkpoint(self):
        return {"schema_version": 1, "algorithm": "tabular_q_learning", "features": list(FEATURES),
                "choices": list(CHOICES), "seed": self.seed, "alpha": self.alpha, "gamma": self.gamma,
                "q": deepcopy(self.q), "updates": self.updates, "training_episodes": self.training_episodes,
                "exploration_rng_state": self.rng.getstate()}

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.checkpoint(), indent=2) + "\n")
        temporary.replace(path)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if (data.get("schema_version") != 1 or data.get("algorithm") != "tabular_q_learning"
                or data.get("features") != list(FEATURES) or data.get("choices") != list(CHOICES)):
            raise ValueError("Checkpoint controller schema differs")
        policy = cls(data["seed"], data["alpha"], data["gamma"])
        if any(len(values) != len(CHOICES) or any(not math.isfinite(v) for v in values)
               for values in data["q"].values()):
            raise ValueError("Checkpoint contains invalid Q values")
        policy.q = data["q"]
        policy.updates, policy.training_episodes = data["updates"], data["training_episodes"]
        def as_tuple(value):
            return tuple(as_tuple(item) for item in value) if isinstance(value, list) else value
        policy.rng.setstate(as_tuple(data["exploration_rng_state"]))
        return policy


def investigate_controlled(env, initial, client, controller, max_calls=14,
                          max_decisions=48, epsilon=0):
    """Execute without learning; return trainable transitions separately.

    An always-ask controller uses exactly the fixed-LLM message protocol. Direct
    actions supply their arguments and public feedback to the same fixed LLM.
    No diagnosis/repair rule or automatic successful fallback is implemented.
    """
    if any(not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0
           for limit in (max_calls, max_decisions)):
        raise ValueError("Call and decision limits must be positive integers")
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be in [0, 1]")
    progress = PublicProgress(initial)
    messages = [{"role": "system", "content": SYSTEM_PROMPT + "\nAction costs: " + json.dumps(COSTS)},
                {"role": "user", "content": json.dumps(initial)}]
    turns, transitions, provider_errors = [], [], []
    attempted_calls = 0
    result = {"success": False, "termination": "controller_decision_limit"}
    for index in range(max_decisions):
        state = progress.features()
        available = progress.available(max_calls)
        choice = controller.select(state, available, epsilon)
        if choice not in available:
            raise ValueError("Controller selected an unavailable choice")
        step = {"decision": index + 1, "state": state, "available": available, "choice": choice}
        before = progress.remaining
        progress.decisions += 1
        action, done, info, completed = None, False, {}, 0
        if choice == "ask_llm":
            attempted_calls += 1
            started = time.monotonic()
            try:
                completion = client.complete(deepcopy(messages))
            except ProviderError as exc:
                provider_errors.append({"call": attempted_calls, "error": str(exc),
                                        "latency_seconds": round(time.monotonic() - started, 3)})
                result = {"success": False, "termination": "provider_error", "error": str(exc)}
                step.update(reward_v2=None, done=True, next_state=progress.features(), available_next=[])
                transitions.append(step)
                break
            completed = 1
            progress.calls += 1
            messages.append({"role": "assistant", "content": completion["content"]})
            turn = {"call": progress.calls, **completion}
            try:
                decision = parse_decision(completion["content"])
                action = decision["action"]
                observation, env_reward, done, info = env.step(action)
                progress.observe(action, observation)
                turn.update(decision=decision, observation=observation, reward=env_reward, done=done)
            except ValueError as exc:
                action = None
                progress.last_tool = "invalid"
                observation = {"error": str(exc), "instruction": "Correct the action and try again."}
                turn["validation_error"] = str(exc)
            turns.append(turn)
            if not done:
                messages.append({"role": "user", "content": json.dumps(observation)})
        else:
            action = deepcopy(DIRECT_ACTIONS[choice])
            observation, _, done, info = env.step(action)
            progress.observe(action, observation)
            messages.append({"role": "user", "content": json.dumps({"action": action, "observation": observation})})
        if done:
            result = {**observation, "termination": info["termination"]}
            result.setdefault("success", False)
        elif progress.calls >= max_calls:
            result = {"success": False, "termination": "model_call_limit"}
            done = True
        elif index + 1 == max_decisions:
            done = True
        step.update(action=action, observation=deepcopy(observation),
                    reward_v2=reward_v2(before - progress.remaining, completed, done, result["success"]),
                    done=done, next_state=progress.features(),
                    available_next=[] if done else progress.available(max_calls))
        transitions.append(step)
        if done:
            break
    if result["termination"] == "provider_error":
        # Censor the entire interrupted episode, including earlier transitions.
        for step in transitions:
            step["reward_v2"] = None
    return {"model": client.model, "outcome": result, "model_calls": len(turns),
            "attempted_calls": attempted_calls, "provider_errors": provider_errors,
            "turns": turns, "trajectory": env.trajectory(), "controller_steps": transitions,
            "controller_return_v2": None if provider_errors else sum(step["reward_v2"] for step in transitions)}
