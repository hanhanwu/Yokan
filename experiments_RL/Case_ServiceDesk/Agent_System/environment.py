"""Core budgeted reset/step environment; optional OpenEnv wrapper lives separately."""

from copy import deepcopy
import inspect

from .application import (FAULTS, ServiceDeskAgent, evaluate_run, make_scenario,
                          verify_repair)


REPAIRS = {
    "use_directory_identity": "Remove identity overrides; use the canonical directory.",
    "preserve_requested_role": "Map each supported role to itself.",
    "propagate_backend_result": "Return the backend outcome through the adapter.",
    "verify_before_closing": "Execute and verify grants before closing tickets.",
}
COSTS = {"inspect": 1, "reproduce": 2, "repair": 2, "verify": 3, "finish": 0}
ARTIFACTS = ("code", "config", "directory", "trace", "state")


class InvestigationEnv:
    """Only reset/step return policy-visible data; private fields are evaluator state.

    Like a local simulator, Python objects are not a security sandbox. Policies
    must use this interface rather than inspect private attributes.
    """

    def __init__(self, budget=24):
        if not isinstance(budget, int) or isinstance(budget, bool) or budget <= 0:
            raise ValueError("budget must be a positive integer")
        self.budget = budget
        self._scenario = None

    def reset(self, seed=0, fault=None, variant="standard"):
        self._scenario = make_scenario(seed, fault, variant)
        self._config = deepcopy(self._scenario.config)
        self._run = ServiceDeskAgent(self._scenario, self._config).process()
        self._remaining = self.budget
        self._done = False
        self._history = []
        self._evidence = {}
        self._last_verification = None
        return {
            "request": deepcopy(self._scenario.request),
            "report": "Investigate whether this access request reached the correct verified outcome; repair any failure.",
            "ticket": deepcopy(self._run.ticket),
            "budget_remaining": self._remaining,
            "tools": {"inspect": list(ARTIFACTS), "reproduce": "Replay from clean data.",
                      "repair": deepcopy(REPAIRS), "verify": "Replay and regression suite.",
                      "finish": {"diagnosis": [*FAULTS, "healthy"],
                                 "evidence": "List evidence IDs supporting your diagnosis."}},
        }

    def _inspect(self, artifact):
        if artifact == "config":
            return deepcopy(self._config)
        if artifact == "directory":
            return deepcopy(self._scenario.directory)
        if artifact == "trace":
            return deepcopy(self._run.trace)
        if artifact == "state":
            return {"ticket": deepcopy(self._run.ticket),
                    "permissions": deepcopy(self._run.permissions)}
        return inspect.getsource(ServiceDeskAgent)

    def _repair(self, name):
        if name == "use_directory_identity":
            self._config["identity_overrides"] = {}
        elif name == "preserve_requested_role":
            self._config["role_map"] = {"viewer": "viewer", "editor": "editor"}
        elif name == "propagate_backend_result":
            self._config["check_backend_result"] = True
        elif name == "verify_before_closing":
            self._config["close_after_verification"] = True
        self._last_verification = None
        return {"applied": name, "scope": "Configuration; use reproduce or verify to execute."}

    def step(self, action):
        if self._scenario is None:
            raise RuntimeError("Call reset before step")
        if self._done:
            raise RuntimeError("Episode ended; call reset")
        self._validate(action)
        action = deepcopy(action)
        tool = action["tool"]
        cost = COSTS[tool]
        if cost > self._remaining:
            self._done = True
            observation = {"error": "insufficient_budget", "budget_remaining": self._remaining}
            return self._record(action, observation, 0.0, {"termination": "budget_exhausted"})
        self._remaining -= cost
        reward = -0.05 * cost
        info = {}
        if tool == "inspect":
            result = self._inspect(action["artifact"])
        elif tool == "reproduce":
            self._run = ServiceDeskAgent(self._scenario, self._config).process()
            result = self._run.snapshot()
        elif tool == "repair":
            result = self._repair(action["name"])
        elif tool == "verify":
            self._last_verification = verify_repair(self._scenario, self._config)
            result = deepcopy(self._last_verification)
        else:
            # Re-evaluate independently. A policy cannot pass by merely claiming
            # success or by omitting the verification step.
            evaluation = verify_repair(self._scenario, self._config)
            diagnosis_correct = action["diagnosis"] == self._scenario.fault
            has_evidence = bool(action["evidence"])
            verified = self._last_verification is not None and evaluation["passed"]
            success = diagnosis_correct and has_evidence and verified
            reward += float(diagnosis_correct and has_evidence) + 3.0 * verified
            result = {"diagnosis_correct": diagnosis_correct, "evidence_supplied": has_evidence,
                      "repair_verified": verified, "success": success}
            info = {"termination": "submitted"}
            self._done = True
        if tool != "finish":
            evidence_id = f"E{len(self._evidence) + 1}"
            self._evidence[evidence_id] = {"action": action, "result": deepcopy(result)}
            observation = {"evidence_id": evidence_id, "result": result}
        else:
            observation = result
        observation["budget_remaining"] = self._remaining
        if not self._done and self._remaining == 0:
            # A zero-cost finish remains available at exactly zero budget.
            info["budget_remaining"] = 0
        return self._record(action, observation, reward, info)

    def _validate(self, action):
        if not isinstance(action, dict) or action.get("tool") not in COSTS:
            raise ValueError("Expected an action with a known tool")
        tool = action["tool"]
        if tool == "inspect" and action.get("artifact") not in ARTIFACTS:
            raise ValueError(f"artifact must be one of {ARTIFACTS}")
        if tool == "repair" and action.get("name") not in REPAIRS:
            raise ValueError(f"name must be one of {tuple(REPAIRS)}")
        if tool == "finish":
            if action.get("diagnosis") not in (*FAULTS, "healthy"):
                raise ValueError("Unknown diagnosis")
            evidence = action.get("evidence")
            if not isinstance(evidence, list) or any(
                not isinstance(item, str) or item not in self._evidence for item in evidence
            ):
                raise ValueError("evidence must contain existing evidence IDs")

    def _record(self, action, observation, reward, info):
        self._history.append({"step": len(self._history) + 1, "action": deepcopy(action),
                              "observation": deepcopy(observation), "reward": reward,
                              "done": self._done, "info": deepcopy(info)})
        return deepcopy(observation), reward, self._done, deepcopy(info)

    def trajectory(self):
        return deepcopy(self._history)

    def evaluator_summary(self):
        """Evaluator-only metadata; do not provide this to a policy."""
        if self._scenario is None:
            raise RuntimeError("Call reset first")
        return {"seed": self._scenario.seed, "injected_fault": self._scenario.fault,
                "initial_checks": evaluate_run(
                    self._scenario, ServiceDeskAgent(self._scenario).process()),
                "cost": self.budget - self._remaining,
                "return": sum(step["reward"] for step in self._history)}
