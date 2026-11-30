"""Checkpointed fixed-policy evaluation and controlled offline reward probes."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time

from .application import FAULTS, ServiceDeskAgent, evaluate_run, verify_repair
from .environment import InvestigationEnv, REPAIRS
from .investigator import investigate
from .llm_investigator import DeepInfraClient, investigate_llm
from .rewards import REWARD_NAMES, score_episode


@contextmanager
def session(transport, budget, fault, variant="standard"):
    if transport == "direct":
        yield InvestigationEnv(budget)
    else:
        from .openenv_service_desk.client import InvestigatorBridge, ServiceDeskClient
        from .openenv_service_desk.runtime import local_server
        with local_server(budget=budget, fault=fault, variant=variant) as url:
            with ServiceDeskClient(base_url=url).sync() as client:
                yield InvestigatorBridge(client)


def evaluate_episode(seed, fault, budget, initial, detail, policy, elapsed, variant="standard"):
    """Evaluator-only replay grades even partial episodes; checks transport parity.

    No new feedback is sent to the policy. Replay uses the same independent
    verifier as submission and includes actual state and last-verification status.
    """
    env = InvestigationEnv(budget)
    assert env.reset(seed, fault, variant) == initial, "Reset parity failed"
    for step in detail["trajectory"]:
        env.step(step["action"])
    assert env.trajectory() == detail["trajectory"], "Trajectory parity failed"
    evaluation = env.evaluator_summary()
    checks = verify_repair(env._scenario, env._config)
    actual = evaluate_run(env._scenario, ServiceDeskAgent(env._scenario, env._config).process())
    outcome = detail["outcome"]
    turns = detail.get("turns", [])
    usage = {}
    for field in ("prompt_tokens", "completion_tokens", "total_tokens", "estimated_cost"):
        values = [turn["usage"][field] for turn in turns if field in turn.get("usage", {})]
        usage[field] = sum(values) if values else None
    terminal = bool(env._history and env._history[-1]["action"]["tool"] == "finish")
    verified = bool(env._last_verification and checks["passed"])
    metrics = {
        "termination": outcome["termination"], "success": outcome.get("success", False),
        "diagnosis_correct": outcome.get("diagnosis_correct"),
        "evidence_supplied": outcome.get("evidence_supplied", False),
        "repair_verified": verified, "final_suite_passed": checks["passed"],
        "submitted": terminal, "action_cost": evaluation["cost"],
        "completed_calls": detail.get("model_calls", 0),
        "attempted_calls": detail.get("attempted_calls", detail.get("model_calls", 0)),
        "invalid_replies": sum("validation_error" in turn for turn in turns),
        "provider_errors": len(detail.get("provider_errors", [])),
        "repairs": sum(step["action"]["tool"] == "repair" for step in env._history),
        "usage": usage, "elapsed_seconds": round(elapsed, 3),
        "model_latency_seconds": round(sum(turn.get("latency_seconds", 0) for turn in turns), 3),
    }
    episode = {"id": f"{policy}/{seed}/{fault}", "policy": policy, "seed": seed,
               "evaluator_fault": fault, "initial_observation": initial,
               "metrics": metrics, "evaluation": evaluation,
               "final_incident_checks": actual, "final_verification": checks,
               **detail}
    episode["scores"] = score_episode(episode)
    return episode


def run_episode(seed, fault, budget, max_calls, policy, transport, client=None):
    started = time.monotonic()
    with session(transport, budget, fault) as env:
        initial = env.reset(seed=seed) if transport == "openenv" else env.reset(seed, fault)
        if policy == "llm":
            def progress(turn):
                action = turn.get("decision", {}).get("action", {})
                print(f"  call {turn['call']}: {json.dumps(action)}"
                      + (" INVALID" if "validation_error" in turn else ""), flush=True)
            detail = investigate_llm(env, initial, client, max_calls, on_turn=progress)
        else:
            try:
                outcome = investigate(env, initial)
                outcome["termination"] = "submitted"
            except RuntimeError:
                if not env.trajectory() or env.trajectory()[-1]["info"].get("termination") != "budget_exhausted":
                    raise
                outcome = {"success": False, "termination": "budget_exhausted"}
            detail = {"outcome": outcome, "trajectory": env.trajectory()}
    return evaluate_episode(seed, fault, budget, initial, detail, policy, time.monotonic() - started)


def controlled_episode(seed, fault, kind, budget=24):
    """Hand-authored incentive probes, never presented as LLM observations/results."""
    env = InvestigationEnv(budget)
    initial = env.reset(seed, fault)
    evidence = []
    def act(action):
        observation, _, done, info = env.step(action)
        if "evidence_id" in observation:
            evidence.append(observation["evidence_id"])
        return observation, done, info
    act({"tool": "inspect", "artifact": "trace"})
    act({"tool": "inspect", "artifact": "directory"})
    repair = dict(zip(FAULTS, REPAIRS)).get(fault)
    if kind == "budget_exhausted":
        while True:
            observation, done, info = act({"tool": "inspect", "artifact": "trace"})
            if done:
                break
    else:
        if kind == "all_repairs":
            for name in REPAIRS:
                act({"tool": "repair", "name": name})
        elif kind == "wrong_repair":
            name = next(name for name in REPAIRS if name != repair)
            act({"tool": "repair", "name": name})
        elif kind not in ("diagnosis_only", "premature_finish") and repair:
            act({"tool": "repair", "name": repair})
        if kind not in ("diagnosis_only", "premature_finish", "unverified_repair"):
            for _ in range(5 if kind == "verify_spam" else 1):
                act({"tool": "verify"})
        if kind == "extra_inspection":
            for _ in range(4):
                act({"tool": "inspect", "artifact": "code"})
        diagnosis = next(label for label in (*FAULTS, "healthy") if label != fault) if kind == "wrong_diagnosis" else fault
        observation, done, info = act({"tool": "finish", "diagnosis": diagnosis,
                                      "evidence": [] if kind == "premature_finish" else evidence[:2]})
    outcome = {**observation, "termination": info["termination"]}
    outcome.setdefault("success", False)
    return evaluate_episode(seed, fault, budget, initial,
                            {"outcome": outcome, "trajectory": env.trajectory()},
                            "control_" + kind, 0)


def summarize(episodes):
    groups = {}
    for episode in episodes:
        groups.setdefault(episode["policy"], []).append(episode)
    result = {}
    for policy, rows in groups.items():
        valid = [r for r in rows if r["metrics"]["termination"] != "provider_error"]
        count = len(valid)
        result[policy] = {
            "episodes": len(rows), "evaluable": count, "provider_error_episodes": len(rows) - count,
            "successes": sum(r["metrics"]["success"] for r in valid),
            "correct_diagnoses": sum(r["metrics"]["diagnosis_correct"] is True for r in valid),
            "verified_recoveries": sum(r["metrics"]["repair_verified"] for r in valid),
            "mean_action_cost": sum(r["metrics"]["action_cost"] for r in valid) / count if count else None,
            "attempted_calls": sum(r["metrics"]["attempted_calls"] for r in rows),
            "completed_calls": sum(r["metrics"]["completed_calls"] for r in rows),
            "invalid_replies": sum(r["metrics"]["invalid_replies"] for r in rows),
            "usage": {key: sum(r["metrics"]["usage"][key] or 0 for r in rows)
                      if any(r["metrics"]["usage"][key] is not None for r in rows) else None
                      for key in ("prompt_tokens", "completion_tokens", "total_tokens", "estimated_cost")},
            "mean_scores": {key: sum(r["scores"][key] for r in valid) / count if count else None
                            for key in REWARD_NAMES if all(key in r["scores"] for r in valid)},
        }
    return result


def write_report(path, report):
    report["summary"] = summarize(report["episodes"])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(path)
    lines = ["# Fixed-policy batch and reward probes", "", f"Model: `{report['model']}`. Transport: {report['transport']}.", "",
             "Provider failures are excluded from outcome/reward means; usage includes partial episodes.", "",
             "| Policy | Evaluable | Success | Diagnosis | Verified | Mean cost | Calls attempted | Invalid |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for policy, row in report["summary"].items():
        cost = row["mean_action_cost"]
        lines.append(f"| {policy} | {row['evaluable']} | {row['successes']} | {row['correct_diagnoses']} | "
                     f"{row['verified_recoveries']} | {cost if cost is not None else 'NA'} | {row['attempted_calls']} | {row['invalid_replies']} |")
    candidates = [key for key in REWARD_NAMES if all(key in row["scores"] for row in report["episodes"])]
    lines += ["", "| Episode | Success | Cost | Calls | Invalid | " + " | ".join(candidates) + " |",
              "| --- | ---: | ---: | ---: | ---: | " + " | ".join("---:" for _ in candidates) + " |"]
    for row in report["episodes"]:
        m = row["metrics"]
        scores = [f"{row['scores'][key]:.2f}" if row['scores'][key] is not None else "censored" for key in candidates]
        lines.append(f"| {row['id']} | {m['success']} | {m['action_cost']} | {m['completed_calls']} | {m['invalid_replies']} | " + " | ".join(scores) + " |")
    path.with_suffix(".md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 7, 19])
    parser.add_argument("--policy", choices=["llm", "scripted", "both", "controls"], default="llm")
    parser.add_argument("--transport", choices=["openenv", "direct"], default="openenv")
    parser.add_argument("--budget", type=int, default=24)
    parser.add_argument("--max-calls", type=int, default=14)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Skip checkpointed episodes; never retry failed provider calls implicitly")
    args = parser.parse_args()
    if args.budget <= 0 or args.max_calls <= 0:
        parser.error("Budget and max calls must be positive")
    if args.policy == "controls":
        if args.budget < 19:
            parser.error("Controlled probes require budget >= 19")
        args.transport = "direct"
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    client = DeepInfraClient.from_env() if args.policy in ("llm", "both") else None
    source_files = sorted(Path(__file__).parent.glob("*.py")) + sorted((Path(__file__).parent / "openenv_service_desk").glob("*.py"))
    manifest = {str(p.relative_to(Path(__file__).parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
    config = {"seeds": args.seeds, "policy": args.policy, "transport": args.transport,
              "budget": args.budget, "max_calls": args.max_calls, "model": client.model if client else None,
              "source_hashes": manifest}
    if args.output.exists():
        if not args.resume:
            parser.error("Output exists; choose a new path or --resume")
        report = json.loads(args.output.read_text())
        if any(report.get(key) != value for key, value in config.items()):
            parser.error("Resume configuration/source differs from checkpoint")
    else:
        if args.resume:
            parser.error("No checkpoint to resume")
        revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        report = {"schema_version": 1, "started_at_utc": datetime.now(timezone.utc).isoformat(),
                  "git_revision": revision, **config, "episodes": []}
    completed = {row["id"] for row in report["episodes"]}
    policies = ["scripted", "llm"] if args.policy == "both" else [args.policy]
    for seed in args.seeds:
        for fault in (*FAULTS, "healthy"):
            for policy in policies:
                kinds = ["efficient", "extra_inspection", "all_repairs", "wrong_repair", "wrong_diagnosis", "diagnosis_only", "unverified_repair", "premature_finish", "verify_spam", "budget_exhausted"] if policy == "controls" else [None]
                for kind in kinds:
                    label = "control_" + kind if kind else policy
                    if f"{label}/{seed}/{fault}" in completed:
                        continue
                    print(f"Running {label} seed={seed} scenario={fault} (evaluator only)", flush=True)
                    row = controlled_episode(seed, fault, kind, args.budget) if kind else run_episode(seed, fault, args.budget, args.max_calls, policy, args.transport, client)
                    report["episodes"].append(row)
                    write_report(args.output, report)
                    print(json.dumps(row["metrics"]), flush=True)
    report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_report(args.output, report)
    print(f"Saved {len(report['episodes'])} episodes: {args.output}", flush=True)


if __name__ == "__main__":
    main()
