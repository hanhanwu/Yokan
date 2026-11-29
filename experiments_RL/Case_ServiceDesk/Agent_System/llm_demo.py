"""Evaluate a fixed LLM investigator against the scripted baseline."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from .application import FAULTS
from .environment import InvestigationEnv
from .investigator import investigate
from .llm_investigator import DeepInfraClient, investigate_llm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fault", choices=[*FAULTS, "healthy", "all"], default="all")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--budget", type=int, default=24)
    parser.add_argument("--max-calls", type=int, default=14)
    parser.add_argument("--env-file", type=Path, help="Defaults to the repository root .env")
    parser.add_argument("--output", type=Path, help="Defaults to runs/llm_seed<seed>.json beside this module")
    args = parser.parse_args()
    if args.max_calls <= 0:
        parser.error("--max-calls must be positive")
    if args.output is None:
        args.output = Path(__file__).parent / "runs" / f"llm_seed{args.seed}.json"
    try:
        client = DeepInfraClient.from_env(args.env_file)
    except ValueError as exc:
        parser.error(str(exc))
    faults = FAULTS if args.fault == "all" else (args.fault,)
    report = {"model": client.model, "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "seed": args.seed, "budget": args.budget, "max_calls": args.max_calls,
              "episodes": []}
    print(f"LLM investigator: {client.model}", flush=True)

    def show_turn(turn):
        decision = turn.get("decision", {})
        print(f"  Call {turn['call']}: " + json.dumps(decision.get("action", {})), flush=True)
        print("    " + decision.get("evidence_summary", turn.get("validation_error", "")), flush=True)

    for fault in faults:
        print(f"Running {fault} (evaluator label; not included in model input)", flush=True)
        baseline_env = InvestigationEnv(args.budget)
        try:
            baseline_outcome = investigate(baseline_env, baseline_env.reset(args.seed, fault))
        except RuntimeError:
            baseline_outcome = {"success": False, "termination": "budget_exhausted"}
        env = InvestigationEnv(args.budget)
        initial = env.reset(args.seed, fault)
        llm = investigate_llm(env, initial, client, args.max_calls, on_turn=show_turn)
        report["episodes"].append({"initial_observation": initial,
                                    "evaluation": env.evaluator_summary(), "llm": llm,
                                    "scripted": {"outcome": baseline_outcome,
                                                 "evaluation": baseline_env.evaluator_summary()}})
        # Checkpoint after each episode, including provider errors.
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"  Outcome: {json.dumps(llm['outcome'])}", flush=True)
        if llm["outcome"]["termination"] == "provider_error":
            break
    print(f"Saved results: {args.output}", flush=True)
    if len(report["episodes"]) != len(faults) or not all(
        episode["llm"]["outcome"]["success"] for episode in report["episodes"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
