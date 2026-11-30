"""Reproduce reward rankings from preserved batch artifacts, without API calls."""

import argparse
import json
from pathlib import Path

from .rewards import REWARD_NAMES, score_episode


def analyze(live, controls):
    candidates = REWARD_NAMES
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


def compare_batches(baseline, improved):
    """Matched descriptive comparison, including explicit early-identity checks."""
    for field in ("model", "seeds", "budget", "max_calls", "transport", "policy"):
        if baseline[field] != improved[field]:
            raise ValueError(f"Batch configuration differs: {field}")
    def index(report):
        result = {(row["seed"], row["evaluator_fault"]): row for row in report["episodes"]}
        if len(result) != len(report["episodes"]):
            raise ValueError("Comparison requires one episode per seed/scenario")
        return result
    before, after = index(baseline), index(improved)
    if before.keys() != after.keys():
        raise ValueError("Batch scenarios differ")
    def early_directory(row):
        actions = [step["action"] for step in row["trajectory"]]
        directory = next((i for i, action in enumerate(actions)
                          if action == {"tool": "inspect", "artifact": "directory"}), None)
        verification = next((i for i, action in enumerate(actions) if action["tool"] == "verify"), None)
        return directory is not None and verification is not None and directory < verification
    pairs = []
    for key, old in before.items():
        new = after[key]
        pairs.append({"seed": key[0], "fault": key[1],
                      "before": {**old["metrics"], "scores_rescored": score_episode(old),
                                 "directory_before_first_verify": early_directory(old)},
                      "after": {**new["metrics"], "scores_rescored": score_episode(new),
                                "directory_before_first_verify": early_directory(new)}})
    eligible = [pair for pair in pairs if all(pair[side]["termination"] != "provider_error" for side in ("before", "after"))]
    aggregate = {}
    for side in ("before", "after"):
        rows = [pair[side] for pair in eligible]
        aggregate[side] = {"episodes": len(rows), "successes": sum(row["success"] for row in rows),
                           "mean_action_cost": sum(row["action_cost"] for row in rows) / len(rows) if rows else None,
                           "completed_calls": sum(row["completed_calls"] for row in rows),
                           "invalid_replies": sum(row["invalid_replies"] for row in rows),
                           "total_tokens": sum(row["usage"]["total_tokens"] or 0 for row in rows),
                           "mean_reward_v2": sum(row["scores_rescored"]["gated_cost_v2"] for row in rows) / len(rows) if rows else None,
                           "identity_directory_before_first_verify": sum(pair[side]["directory_before_first_verify"] for pair in eligible if pair["fault"] == "identity_mapping")}
    return {"matched_evaluable_pairs": len(eligible), "censored_pairs": len(pairs) - len(eligible),
            "aggregate": aggregate, "pairs": pairs,
            "interpretation": "Both prompt and response protocol changed together; this is not an ablation or an RL improvement. Hosted generations may vary."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="Optional original live batch for matched before/after comparison")
    args = parser.parse_args()
    result = analyze(json.loads(args.live.read_text()), json.loads(args.controls.read_text()))
    if args.baseline:
        result["before_after"] = compare_batches(json.loads(args.baseline.read_text()), json.loads(args.live.read_text()))
    result["input_files"] = {"live": str(args.live), "controls": str(args.controls)}
    if args.baseline:
        result["input_files"]["baseline"] = str(args.baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    display = {key: value for key, value in result.items() if key not in ("comparisons", "before_after")}
    if "before_after" in result:
        display["before_after"] = result["before_after"]["aggregate"]
    print(json.dumps(display, indent=2))


if __name__ == "__main__":
    main()
