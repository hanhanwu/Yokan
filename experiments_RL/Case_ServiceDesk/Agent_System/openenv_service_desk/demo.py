"""Run investigators over a temporary local OpenEnv server and export results."""

import argparse
import json
from pathlib import Path

from ..application import FAULTS
from ..environment import InvestigationEnv
from ..investigator import investigate
from ..llm_investigator import DeepInfraClient, investigate_llm
from .client import InvestigatorBridge, ServiceDeskClient
from .runtime import local_server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=["scripted", "llm"], default="scripted")
    parser.add_argument("--fault", choices=[*FAULTS, "healthy", "all"], default="all")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-calls", type=int, default=14)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.max_calls <= 0:
        parser.error("--max-calls must be positive")
    if args.output is None:
        args.output = Path(__file__).resolve().parents[1] / "runs" / f"openenv_{args.policy}_seed{args.seed}.json"
    llm_client = DeepInfraClient.from_env() if args.policy == "llm" else None
    faults = FAULTS if args.fault == "all" else (args.fault,)
    report = {"transport": "OpenEnv 0.15.0 WebSocket on loopback",
              "policy": args.policy, "seed": args.seed, "episodes": []}

    def show_turn(turn):
        decision = turn.get("decision", {})
        print(f"  Call {turn['call']}: {json.dumps(decision.get('action', {}))}", flush=True)
        print("    " + decision.get("evidence_summary", turn.get("validation_error", "")), flush=True)

    for fault in faults:
        print(f"Running {fault} through OpenEnv ({args.policy})", flush=True)
        local = InvestigationEnv()
        expected_initial = local.reset(args.seed, fault)
        expected_outcome = investigate(local, expected_initial)
        with local_server(fault=fault) as url:
            with ServiceDeskClient(base_url=url).sync() as client:
                remote = InvestigatorBridge(client)
                initial = remote.reset(args.seed)
                if initial != expected_initial:
                    raise AssertionError("OpenEnv reset differs from local reset")
                if args.policy == "scripted":
                    outcome = investigate(remote, initial)
                    parity = (outcome == expected_outcome and remote.trajectory() == local.trajectory())
                    if not parity:
                        raise AssertionError("OpenEnv trajectory differs from the local baseline")
                    detail = {"outcome": outcome, "trajectory": remote.trajectory(), "parity": parity}
                else:
                    detail = investigate_llm(remote, initial, llm_client, args.max_calls, show_turn)
                    outcome = detail["outcome"]
                state = client.state().model_dump()
                report["episodes"].append({"evaluator_fault": fault, "initial_observation": initial,
                                           "investigation": detail, "public_state": state,
                                           "scripted_local": local.evaluator_summary()})
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"  success={outcome['success']} cost={state['cost']} return={state['total_reward']:.2f}", flush=True)
        if outcome.get("termination") == "provider_error":
            break
    print(f"Saved results: {args.output}", flush=True)
    if len(report["episodes"]) != len(faults) or not all(
        item["investigation"]["outcome"]["success"] for item in report["episodes"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
