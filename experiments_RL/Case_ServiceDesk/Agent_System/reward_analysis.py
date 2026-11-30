"""Reproduce reward rankings from preserved batch artifacts, without API calls."""

import argparse
import json
from pathlib import Path

from .rewards import score_episode


def analyze(live, controls):
    candidates = ("current", "success_only", "gated_cost", "dense_naive")
    probes = controls["episodes"]
    indexed = {(row["seed"], row["evaluator_fault"], row["policy"]): row for row in probes}
    comparisons = []
    for good in probes:
        if good["policy"] != "control_efficient":
            continue
        seed, fault = good["seed"], good["evaluator_fault"]
        for kind in ("extra_inspection", "all_repairs", "verify_spam", "wrong_diagnosis",
                     "diagnosis_only", "unverified_repair", "premature_finish", "budget_exhausted", "wrong_repair"):
            bad = indexed[seed, fault, "control_" + kind]
            comparisons.append({"seed": seed, "fault": fault, "preferred": good["id"],
                                "alternative": bad["id"], "reason": "efficiency" if bad["metrics"]["success"] else "completion",
                                "margins": {key: score_episode(good)[key] - score_episode(bad)[key] for key in candidates}})
    ranking = {key: {"pairs": len(comparisons),
                     "preferred_higher": sum(row["margins"][key] > 1e-9 for row in comparisons),
                     "ties": sum(abs(row["margins"][key]) <= 1e-9 for row in comparisons),
                     "reversed": sum(row["margins"][key] < -1e-9 for row in comparisons)} for key in candidates}
    sensitivity = []
    all_rows = live["episodes"] + probes
    for cost_weight in (.02, .05, .1):
        scored = []
        for row in all_rows:
            m = row["metrics"]
            if m["termination"] == "provider_error":
                continue
            score = (4 if m["success"] else -1) - cost_weight * m["action_cost"] - .02 * m["completed_calls"] - .05 * m["invalid_replies"]
            scored.append((m["success"], score))
        success = [value for passed, value in scored if passed]
        failure = [value for passed, value in scored if not passed]
        sensitivity.append({"action_cost_weight": cost_weight, "minimum_success": min(success),
                            "maximum_failure": max(failure), "all_success_above_failure": min(success) > max(failure)})
    failures = [row for row in probes if not row["metrics"]["success"]]
    return {"live_episodes": len(live["episodes"]), "controlled_episodes": len(probes),
            "controlled_failures": len(failures), "ranking_checks": ranking,
            "positive_failure_scores": {key: sum(score_episode(row)[key] > 0 for row in failures) for key in candidates},
            "cost_weight_sensitivity": sensitivity, "comparisons": comparisons,
            "interpretation": "Hand-authored pair preferences test incentives, not learned behavior or statistical generalization."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(json.loads(args.live.read_text()), json.loads(args.controls.read_text()))
    result["input_files"] = {"live": str(args.live), "controls": str(args.controls)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "comparisons"}, indent=2))


if __name__ == "__main__":
    main()
