"""Deterministic enterprise agent, tool implementations, and independent checks.

No network, model API, or real enterprise accounts are used.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import random


FAULTS = ("identity_mapping", "role_mapping", "adapter_success", "premature_close")


@dataclass
class Scenario:
    seed: int
    fault: str
    directory: dict
    request: dict
    config: dict


def make_scenario(seed=0, fault=None):
    rng = random.Random(seed)
    fault = rng.choice(FAULTS) if fault is None else fault
    if fault not in (*FAULTS, "healthy"):
        raise ValueError(f"Unknown fault: {fault}")
    ids = rng.sample(range(1000, 9999), 3)
    directory = {
        "alex@example.test": {"id": f"employee-{ids[0]}", "eligible": True},
        "blair@example.test": {"id": f"employee-{ids[1]}", "eligible": True},
        "casey@example.test": {"id": f"employee-{ids[2]}", "eligible": False},
    }
    request = {
        "ticket": f"ACCESS-{rng.randrange(10000, 99999)}",
        "email": "alex@example.test",
        "workspace": rng.choice(["research", "platform", "analytics"]),
        "role": "editor",
        "approved": True,
    }
    config = {
        "identity_overrides": {},
        "role_map": {"viewer": "viewer", "editor": "editor"},
        "check_backend_result": True,
        "close_after_verification": True,
    }
    if fault == "identity_mapping":
        config["identity_overrides"][request["email"]] = directory["blair@example.test"]["id"]
    elif fault == "role_mapping":
        config["role_map"]["editor"] = "viewer"
    elif fault == "adapter_success":
        config["check_backend_result"] = False
    elif fault == "premature_close":
        config["close_after_verification"] = False
    return Scenario(seed, fault, directory, request, config)


@dataclass
class Run:
    request: dict
    ticket: dict = field(default_factory=lambda: {"status": "open", "message": ""})
    permissions: list = field(default_factory=list)
    trace: list = field(default_factory=list)

    def event(self, tool, arguments, result):
        self.trace.append({"index": len(self.trace), "tool": tool,
                           "arguments": deepcopy(arguments), "result": deepcopy(result)})
        return result

    def snapshot(self):
        return asdict(self)


class ServiceDeskAgent:
    """A fixed workflow with directory, policy, approval, access, and ticket tools."""

    def __init__(self, scenario, config=None):
        self.scenario = scenario
        self.config = deepcopy(scenario.config if config is None else config)

    def resolve_identity(self, run):
        email = run.request["email"]
        record = self.scenario.directory[email]
        identity = self.config["identity_overrides"].get(email, record["id"])
        return run.event("directory.resolve", {"email": email},
                         {"employee_id": identity, "eligible": record["eligible"]})

    def grant_access(self, run, identity, role, attempt):
        # Every request has a reproducible transient backend failure on its first
        # grant attempt. The agent must detect it and retry once.
        success = attempt > 0
        args = {"employee_id": identity, "workspace": run.request["workspace"], "role": role}
        result = run.event("permissions.backend_grant", args,
                           {"success": success, "error": None if success else "temporary_unavailable"})
        if success and args not in run.permissions:
            run.permissions.append(deepcopy(args))
        reported = result["success"] if self.config["check_backend_result"] else True
        return run.event("permissions.adapter", args, {"success": reported})["success"]

    def close_ticket(self, run, status, message):
        run.ticket = {"status": status, "message": message}
        run.event("tickets.update", {"ticket": run.request["ticket"]}, run.ticket)

    def process(self, request=None):
        run = Run(deepcopy(self.scenario.request if request is None else request))
        identity = self.resolve_identity(run)
        eligible = run.event("policy.check", {"email": run.request["email"]},
                             {"eligible": identity["eligible"]})["eligible"]
        approved = run.event("approvals.check", {"ticket": run.request["ticket"]},
                             {"approved": run.request["approved"]})["approved"]
        if not eligible or not approved:
            self.close_ticket(run, "denied", "Eligibility and approval are required.")
            return run
        if not self.config["close_after_verification"]:
            self.close_ticket(run, "completed", "Access request accepted.")
            return run
        role = self.config["role_map"][run.request["role"]]
        for attempt in range(2):
            if self.grant_access(run, identity["employee_id"], role, attempt):
                break
        expected = {"employee_id": identity["employee_id"],
                    "workspace": run.request["workspace"], "role": role}
        verified = run.event("permissions.read", expected,
                             {"has_access": expected in run.permissions})["has_access"]
        self.close_ticket(run, "completed" if verified else "failed",
                          "Access verified." if verified else "Access could not be verified.")
        return run


def evaluate_run(scenario, run):
    """Check authoritative state using the request, never the agent's mappings.

    This evaluator is outside the repairable agent configuration.
    """
    request = run.request
    record = scenario.directory[request["email"]]
    allowed = record["eligible"] and request["approved"]
    desired = {"employee_id": record["id"], "workspace": request["workspace"],
               "role": request["role"]}
    actual = run.permissions
    return {
        "requested_access_correct": (desired in actual) if allowed else not actual,
        "no_unexpected_grants": all(allowed and grant == desired for grant in actual),
        "ticket_status_correct": run.ticket["status"] == ("completed" if allowed else "denied"),
    }


def verify_repair(scenario, config):
    """Fresh replay plus regressions; does not alter the incident's runtime data."""
    requests = {"incident_replay": deepcopy(scenario.request)}
    for email in scenario.directory:
        for approved in (False, True):
            for role in ("viewer", "editor"):
                name = f"{email}/approved={approved}/role={role}"
                requests[name] = {**scenario.request, "email": email,
                                  "approved": approved, "role": role}
    cases = {}
    for name, request in requests.items():
        run = ServiceDeskAgent(scenario, config).process(request)
        checks = evaluate_run(scenario, run)
        cases[name] = {"passed": all(checks.values()), "checks": checks}
    return {"passed": all(case["passed"] for case in cases.values()), "cases": cases}
