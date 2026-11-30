"""Prepare a reviewable controller experiment; CLI never trains or calls a model.

The Python harness supports explicitly requested live runs and enforces the
split boundary. This preparation command only saves a manifest and zero-update
checkpoint. No live model client is created here.
"""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

from .application import FAULTS
from .batch import evaluate_episode, session
from .controller import CHOICES, FEATURES, TabularController, investigate_controlled
from .llm_investigator import investigate_llm


@dataclass(frozen=True)
class EpisodeSpec:
    split: str
    variant: str
    seed: int
    fault: str

    @property
    def key(self):
        return f"{self.variant}/{self.seed}/{self.fault}"


SPLIT_DEFINITIONS = {
    "train": {"variants": ("standard", "alternate_requester", "viewer_request"),
              "seeds": (11, 23, 37, 53)},
    "validation": {"variants": ("renamed_directory",), "seeds": (101, 103)},
    "test": {"variants": ("combined_request", "retry_depth"), "seeds": (211, 223)},
}


def scenario_splits():
    return {split: tuple(EpisodeSpec(split, variant, seed, fault)
                         for variant in definition["variants"] for seed in definition["seeds"]
                         for fault in (*FAULTS, "healthy"))
            for split, definition in SPLIT_DEFINITIONS.items()}


def validate_spec(spec):
    if spec not in scenario_splits().get(spec.split, ()):
        raise ValueError("Scenario is not a member of the frozen experiment split")


def run_prepared_episode(spec, client, policy, controller=None, *, learn=False,
                         epsilon=0, budget=24, max_calls=14, max_decisions=48,
                         transport="openenv", evidence_aware=False):
    """Shared split-checked episode harness; the CLI remains preparation-only."""
    validate_spec(spec)
    if policy not in ("fixed_llm", "untrained_controller", "trained_controller"):
        raise ValueError("Unknown comparison policy")
    if spec.split != "train" and (learn or epsilon != 0):
        raise ValueError("Validation/test episodes must be frozen with epsilon=0 and no learning")
    if policy == "fixed_llm" and (learn or epsilon != 0):
        raise ValueError("Fixed LLM cannot learn or explore")
    if policy == "fixed_llm" and controller is not None:
        raise ValueError("Fixed LLM does not accept a controller")
    if policy != "fixed_llm" and controller is None:
        raise ValueError("Controller policy requires an explicit checkpoint")
    if policy == "untrained_controller" and (learn or controller.updates != 0):
        raise ValueError("Untrained reference must have zero updates and cannot learn")
    if policy == "trained_controller" and not learn and controller.updates == 0:
        raise ValueError("Trained evaluation requires a checkpoint with learning updates")
    if transport not in ("openenv", "direct"):
        raise ValueError("Unknown transport")
    before = controller.checkpoint() if controller else None
    started = time.monotonic()
    with session(transport, budget, spec.fault, spec.variant) as env:
        initial = env.reset(spec.seed) if transport == "openenv" else env.reset(spec.seed, spec.fault, spec.variant)
        if policy == "fixed_llm":
            detail = investigate_llm(env, initial, client, max_calls)
        elif evidence_aware:
            from .evidence_controller import investigate_evidence_aware
            detail = investigate_evidence_aware(env, initial, client, controller, max_calls,
                                                max_decisions, epsilon)
        else:
            detail = investigate_controlled(env, initial, client, controller, max_calls,
                                             max_decisions, epsilon)
    row = evaluate_episode(spec.seed, spec.fault, budget, initial, detail, policy,
                           time.monotonic() - started, spec.variant)
    row.update(id=f"{policy}/{spec.key}", split=spec.split, evaluator_variant=spec.variant,
               budget=budget, max_calls=max_calls, max_decisions=max_decisions, transport=transport,
               controller_updates_before=before["updates"] if before else None,
               evaluation_epsilon=epsilon)
    row["controller_checkpoint_sha256"] = hashlib.sha256(
        json.dumps(before, sort_keys=True).encode()).hexdigest() if before else None
    if controller:
        if detail["controller_return_v2"] != row["scores"]["gated_cost_v2"]:
            # Float accumulation can differ by roundoff only.
            import math
            if (detail["controller_return_v2"] is None or row["scores"]["gated_cost_v2"] is None
                    or not math.isclose(detail["controller_return_v2"], row["scores"]["gated_cost_v2"], abs_tol=1e-10)):
                raise AssertionError("Step rewards disagree with independent episode rescoring")
        if not learn and epsilon == 0 and controller.checkpoint() != before:
            raise AssertionError("Frozen evaluation changed the controller")
    row["training_update"] = bool(controller and learn and controller.learn_episode(detail))
    return row


def validation_rank(rows):
    """Rank complete frozen validation runs; test results cannot select weights."""
    expected = {spec.key for spec in scenario_splits()["validation"]}
    keys, settings = set(), set()
    for row in rows:
        if row["split"] != "validation" or row.get("training_update") or row.get("evaluation_epsilon") != 0:
            raise ValueError("Checkpoint selection requires frozen validation episodes")
        if (row["policy"] != "trained_controller" or not row.get("controller_checkpoint_sha256")
                or not row.get("controller_updates_before", 0)):
            raise ValueError("Checkpoint selection requires a trained controller checkpoint")
        key = f"{row['evaluator_variant']}/{row['seed']}/{row['evaluator_fault']}"
        if key in keys:
            raise ValueError("Duplicate validation scenario")
        keys.add(key)
        if row["metrics"]["termination"] == "provider_error":
            raise ValueError("Provider-interrupted validation cannot select a checkpoint")
        settings.add((row["model"], row["budget"], row["max_calls"], row["max_decisions"],
                      row["transport"], row["policy"], row.get("controller_checkpoint_sha256")))
    if keys != expected or len(settings) != 1:
        raise ValueError("Need complete validation coverage from one frozen checkpoint/configuration")
    return (sum(row["metrics"]["success"] for row in rows),
            -sum(row["metrics"]["action_cost"] for row in rows) / len(rows),
            -sum(row["metrics"]["completed_calls"] for row in rows) / len(rows))


def comparison_table(rows):
    """Final test-only comparison; paired, same-budget, same-model, frozen runs.

    Provider-interrupted scenarios are excluded across all policies together,
    with their counts reported. This avoids comparing different scenario mixes.
    """
    policies = ("fixed_llm", "untrained_controller", "trained_controller")
    expected = {spec.key for spec in scenario_splits()["test"]}
    indexed = {policy: {} for policy in policies}
    policy_checkpoints = {policy: set() for policy in policies if policy != "fixed_llm"}
    config = None
    for row in rows:
        if row["split"] != "test" or row.get("training_update") or row.get("evaluation_epsilon") != 0:
            raise ValueError("Final comparison requires frozen test episodes")
        policy = row["policy"]
        if policy not in indexed:
            raise ValueError("Unknown comparison policy")
        if policy in policy_checkpoints:
            if not row.get("controller_checkpoint_sha256"):
                raise ValueError("Comparison requires a controller checkpoint identity")
            updates = row.get("controller_updates_before", 0)
            if (policy == "trained_controller" and updates <= 0) or (policy == "untrained_controller" and updates != 0):
                raise ValueError("Controller label does not match learning updates")
            policy_checkpoints[policy].add(row["controller_checkpoint_sha256"])
        key = f"{row['evaluator_variant']}/{row['seed']}/{row['evaluator_fault']}"
        if key in indexed[policy]:
            raise ValueError("Duplicate policy/scenario pair")
        indexed[policy][key] = row
        settings = (row["model"], row["budget"], row["max_calls"], row["max_decisions"], row["transport"])
        if config is None:
            config = settings
        if settings != config:
            raise ValueError("Model, budgets, decision cap, or transport differ")
    if any(set(values) != expected for values in indexed.values()):
        raise ValueError("Every policy must cover the entire frozen test split")
    if any(len(checkpoints) != 1 for checkpoints in policy_checkpoints.values()):
        raise ValueError("Each controller policy must use one frozen checkpoint")
    eligible = [key for key in sorted(expected) if all(
        indexed[policy][key]["metrics"]["termination"] != "provider_error" for policy in policies)]
    common_success = [key for key in eligible if all(indexed[p][key]["metrics"]["success"] for p in policies)]
    result = {"matched_evaluable_scenarios": len(eligible), "censored_scenarios": len(expected) - len(eligible),
              "common_success_scenarios": len(common_success), "policies": {}}
    for policy in policies:
        metrics = [indexed[policy][key]["metrics"] for key in eligible]
        all_rows = list(indexed[policy].values())
        count = len(metrics)
        result["policies"][policy] = {
            "episodes": len(all_rows), "evaluable": count,
            "successes": sum(m["success"] for m in metrics),
            "correct_diagnoses": sum(m["diagnosis_correct"] is True for m in metrics),
            "verified_outcomes": sum(m["repair_verified"] for m in metrics),
            "mean_action_cost": sum(m["action_cost"] for m in metrics) / count if count else None,
            "mean_model_calls": sum(m["completed_calls"] for m in metrics) / count if count else None,
            "invalid_replies": sum(m["invalid_replies"] for m in metrics),
            "provider_error_episodes": sum(r["metrics"]["termination"] == "provider_error" for r in all_rows),
            "total_tokens_including_partial": sum(r["metrics"]["usage"]["total_tokens"] or 0 for r in all_rows),
            "mean_reward_v2": sum(indexed[policy][key]["scores"]["gated_cost_v2"] for key in eligible) / count if count else None,
            "mean_cost_on_common_success": sum(indexed[policy][key]["metrics"]["action_cost"] for key in common_success) / len(common_success) if common_success else None,
        }
    return result


def preparation_manifest():
    splits = scenario_splits()
    source = Path(__file__).parent
    files = sorted(source.glob("*.py")) + sorted((source / "openenv_service_desk").glob("*.py"))
    return {"schema_version": 1, "status": "prepared_not_trained", "live_calls": 0,
            "training_episodes_executed": 0, "controller": "tabular_q_learning",
            "features": list(FEATURES), "choices": list(CHOICES), "gamma": 1.0, "alpha": .2,
            "reward": "(4 if success else -1) - 0.05*action_cost - 0.02*completed_calls",
            "budget": 24, "max_calls": 14, "max_controller_decisions": 48,
            "checkpoint_selection": "Validation success first, then lower action cost; never select on test",
            "evaluation": {"policies": ["fixed_llm", "untrained_controller", "trained_controller"],
                           "learning": False, "epsilon": 0,
                           "untrained_tie_break": "Ask the LLM; exact baseline protocol parity is tested",
                           "training_schedule": "Choose episode/call budget after user review; not executed",
                           "robustness": "Pilot one learning seed, then repeat multiple learning seeds before stronger claims"},
            "limitations": ["Known four fault mechanisms; test variants are not unseen fault families",
                            "Controller features omit raw evidence semantics and are not guaranteed Markov",
                            "Evidence IDs are validated for existence, not semantic explanation quality",
                            "No training success or cost improvement has been measured"],
            "evaluator_only_splits": {split: [asdict(spec) for spec in specs] for split, specs in splits.items()},
            "source_sha256": {str(path.relative_to(source)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New preparation directory; no API client or training is started")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new preparation directory")
    args.output.mkdir(parents=True)
    manifest = preparation_manifest()
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    TabularController(seed=0).save(args.output / "untrained_controller.json")
    print(json.dumps({"status": manifest["status"], "live_calls": 0, "training_episodes": 0,
                      "split_sizes": {name: len(specs) for name, specs in scenario_splits().items()},
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
