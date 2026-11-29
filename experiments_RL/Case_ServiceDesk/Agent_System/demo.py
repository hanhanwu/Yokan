"""Run from the repository root with python3 -m <package>.demo."""

import argparse
import json
from pathlib import Path

from .application import FAULTS
from .environment import InvestigationEnv
from .investigator import investigate


def main():
    parser = argparse.ArgumentParser(description="Service-desk investigation baseline")
    parser.add_argument("--fault", choices=[*FAULTS, "healthy", "all"], default="all")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, help="Write trajectories and evaluator results to JSON")
    args = parser.parse_args()
    results = []
    faults = FAULTS if args.fault == "all" else (args.fault,)
    for fault in faults:
        env = InvestigationEnv()
        initial = env.reset(seed=args.seed, fault=fault)
        outcome = investigate(env, initial)
        summary = env.evaluator_summary()
        results.append({"evaluation": summary, "initial_observation": initial,
                        "outcome": outcome, "trajectory": env.trajectory()})
        print(f"{fault:18s} success={outcome['success']} "
              f"cost={summary['cost']} return={summary['return']:.2f}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")
        print(f"Trajectories written to {args.output}")
    if not all(result["outcome"]["success"] for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
