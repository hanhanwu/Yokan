"""Bounded live evidence-aware controller pilot with frozen held-out evaluation."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time

from .controller_experiment import (comparison_table, preparation_manifest, run_prepared_episode,
                                    scenario_splits, validation_rank)
from .evidence_controller import ENCODER_VERSION, EvidenceController, SUMMARY_FORMAT, SUMMARY_PROMPT
from .llm_investigator import DeepInfraClient, ProviderError


class ResourceLimit(RuntimeError):
    pass


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


class MeteredClient:
    """Count every attempted request, including errors; never silently retry/cache."""
    def __init__(self, client, limit, path):
        self.client, self.model, self.limit, self.path = client, client.model, limit, Path(path)
        self.calls = 0
        self.phase, self.phase_limit, self.phase_calls = "unset", 0, 0
        self.episode = None

    def start_phase(self, name, limit):
        self.phase, self.phase_limit, self.phase_calls = name, limit, 0

    def can_start_episode(self, max_calls=14):
        return min(self.limit - self.calls, self.phase_limit - self.phase_calls) >= max_calls

    def complete(self, messages, response_format=None):
        if self.calls >= self.limit or self.phase_calls >= self.phase_limit:
            raise ResourceLimit("Experiment call budget exhausted")
        self.calls += 1
        self.phase_calls += 1
        record = {"attempt": self.calls, "phase": self.phase, "episode": self.episode,
                  "kind": "evidence_summary" if response_format == SUMMARY_FORMAT else "decision",
                  "model": self.model,
                  "request_sha256": hashlib.sha256(json.dumps({"messages": messages,
                      "response_format": response_format}, sort_keys=True).encode()).hexdigest()}
        started = time.monotonic()
        try:
            result = (self.client.complete(messages) if response_format is None else
                      self.client.complete(messages, response_format=response_format))
            record.update(status="completed", usage=result.get("usage", {}))
            return result
        except ProviderError as exc:
            record.update(status="provider_error", error=str(exc))
            raise
        finally:
            record["latency_seconds"] = round(time.monotonic() - started, 3)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as stream:
                stream.write(json.dumps(record) + "\n")


def training_schedule(limit=30, seed=41):
    # A balanced 30-scenario subset covers every training variant/fault at two seeds.
    specs = sorted(scenario_splits()["train"], key=lambda spec: (spec.seed, spec.variant, spec.fault))[:limit]
    random.Random(seed).shuffle(specs)
    return specs


def render_report(report):
    lines = ["# Evidence-aware RL controller pilot", "", f"Status: {report['status']}",
             f"Model: `{report['model']}`. Encoder: `{ENCODER_VERSION}`.",
             f"Provider attempts: {report['provider_attempts']} / {report['max_live_calls']}.",
             "", "All decision and evidence-summary calls count toward cost and the 14-call episode cap.",
             "The fixed LLM has no separate summarizer. Both controller columns use the same summary architecture.",
             ""]
    if "comparison" in report:
        lines += ["| Policy | Success | Diagnosis | Verified | Mean action cost | Mean calls | Mean reward | Provider errors |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for policy, metrics in report["comparison"]["policies"].items():
            def number(key):
                value = metrics[key]
                return f"{value:.3f}" if value is not None else "NA"
            lines.append(f"| {policy} | {metrics['successes']}/{metrics['evaluable']} | "
                         f"{metrics['correct_diagnoses']} | {metrics['verified_outcomes']} | "
                         f"{number('mean_action_cost')} | {number('mean_model_calls')} | "
                         f"{number('mean_reward_v2')} | {metrics['provider_error_episodes']} |")
        lines += ["", f"Common successful scenarios across all three policies: {report['comparison']['common_success_scenarios']}.",
                  "", "| Policy | Mean cost on common successes |",
                  "| --- | ---: |"]
        for policy, metrics in report["comparison"]["policies"].items():
            value = metrics["mean_cost_on_common_success"]
            lines.append(f"| {policy} | {value if value is not None else 'NA'} |")
    lines += ["", "This is one small pilot with one learner seed and known fault families. It is not an LLM-weight update.",
              "Checkpoint selection uses validation only. Test results must not be used to tune this run.",
              "Summaries cite existing evidence IDs; factual faithfulness and explanation quality are not graded."]
    return "\n".join(lines) + "\n"


def run_pilot(output, raw_client, *, transport="openenv", max_live_calls=1500,
              train_episodes=30, seed=0):
    output = Path(output)
    if output.exists():
        raise ValueError("Output exists; choose a new run directory")
    if not 15 <= train_episodes <= 30:
        raise ValueError("First pilot supports 15-30 scheduled training episodes")
    output.mkdir(parents=True)
    learner = EvidenceController(seed=seed)
    learner.save(output / "untrained.json")
    ledger = MeteredClient(raw_client, max_live_calls, output / "provider_calls.jsonl")
    schedule = training_schedule(train_episodes)
    manifest = preparation_manifest()
    manifest.update(status="authorized_live_pilot", controller="linear_q_learning_with_evidence_summaries",
                    encoder=ENCODER_VERSION, alpha=learner.alpha, learner_seed=seed, model=raw_client.model,
                    feature_dimension=learner.dimension,
                    evidence_inputs="Frozen-LLM facts and open questions from public tool observations; generic signed word/bigram hashing",
                    train_schedule=[asdict(spec) for spec in schedule], max_live_calls=max_live_calls,
                    phase_caps={"smoke": 14, "train": 350, "validation": 280, "test": 840},
                    summary_prompt=SUMMARY_PROMPT, summary_response_format=SUMMARY_FORMAT,
                    checkpoint_schedule="After episode 15 and at the end; choose using validation only",
                    comparison_note="Untrained and trained evidence-aware controllers pay for summaries; fixed LLM does not",
                    limitations=["One learner seed and small bounded training subset; no convergence/optimality claim",
                        "Known fault families; test variants are not unseen mechanisms",
                        "Summary reference existence is checked; factual faithfulness is not graded",
                        "Linear off-policy Q-learning on a partial observation may fail to improve"])
    manifest["evaluation"]["untrained_tie_break"] = "Ask the LLM; evidence-aware path also pays for summary calls, so it is not fixed-LLM protocol parity"
    manifest["evaluation"]["training_schedule"] = "Balanced subset up to 30 episodes, exploration 0.6 to 0.2; training phase call cap 350"
    save_json(output / "manifest.json", manifest)
    report = {"status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "model": raw_client.model, "max_live_calls": max_live_calls, "provider_attempts": 0,
              "transport": transport, "training": [], "validation": {}, "test": [], "checkpoints": []}

    def checkpoint_report():
        report["provider_attempts"] = ledger.calls
        save_json(output / "report.json", report)
        (output / "report.md").write_text(render_report(report))

    def episode(spec, policy, controller=None, *, learn=False, epsilon=0, prefix=""):
        if not ledger.can_start_episode(14):
            raise ResourceLimit("Not enough reserved calls to start a complete episode")
        ledger.episode = prefix + policy + "/" + spec.key
        print(f"{ledger.phase}: {ledger.episode}", flush=True)
        row = run_prepared_episode(spec, ledger, policy, controller, learn=learn, epsilon=epsilon,
                                    transport=transport, evidence_aware=policy != "fixed_llm")
        row["run_episode_id"] = ledger.episode
        save_json(output / "episodes" / (ledger.episode.replace("/", "__") + ".json"), row)
        metrics = row["metrics"]
        print(f"  success={metrics['success']} cost={metrics['action_cost']} calls={metrics['completed_calls']} "
              f"summaries={row.get('summary_calls', 0)} return={row['scores']['gated_cost_v2']} "
              f"termination={metrics['termination']} total_calls={ledger.calls}", flush=True)
        return row

    try:
        ledger.start_phase("smoke", 14)
        smoke_spec = next(spec for spec in scenario_splits()["train"] if spec.variant == "standard" and spec.fault == "healthy")
        smoke = episode(smoke_spec, "untrained_controller", EvidenceController(seed=seed))
        report["smoke"] = smoke
        if smoke["metrics"]["termination"] in ("provider_error", "invalid_summary") or smoke.get("summary_calls", 0) == 0:
            raise RuntimeError("Evidence-summary smoke check did not pass")
        checkpoint_report()

        ledger.start_phase("train", 350)
        for index, spec in enumerate(schedule):
            if not ledger.can_start_episode(14):
                report["training_stop_reason"] = "training_call_cap"
                break
            epsilon = .6 - .4 * index / max(len(schedule) - 1, 1)
            row = episode(spec, "trained_controller", learner, learn=True, epsilon=epsilon,
                          prefix=f"train{index + 1:03d}/")
            report["training"].append(row)
            learner.save(output / "latest.json")
            if index + 1 == 15 and learner.updates:
                name = "checkpoint_015.json"
                learner.save(output / name)
                report["checkpoints"].append(name)
            checkpoint_report()
        if not learner.updates:
            raise RuntimeError("No learning updates were produced")
        learner.save(output / "checkpoint_final.json")
        report["checkpoints"].append("checkpoint_final.json")
        report["learner_updates"] = learner.updates
        report["learned_episodes"] = learner.training_episodes

        ledger.start_phase("validation", 280)
        candidates = []
        for name in report["checkpoints"]:
            candidate = EvidenceController.load(output / name)
            rows = [episode(spec, "trained_controller", candidate, prefix=name + "/")
                    for spec in scenario_splits()["validation"]]
            report["validation"][name] = rows
            try:
                rank = validation_rank(rows)
                candidates.append((rank, name))
            except ValueError as exc:
                report.setdefault("invalid_validation_candidates", {})[name] = str(exc)
            checkpoint_report()
        if not candidates:
            raise RuntimeError("No complete valid validation candidate")
        # Stable earlier-candidate tie breaking; never inspect test outcomes here.
        best_rank, best_name = max(candidates, key=lambda item: item[0])
        chosen = EvidenceController.load(output / best_name)
        chosen.save(output / "selected.json")
        report["selected_checkpoint"], report["validation_rank"] = best_name, best_rank
        report["selected_checkpoint_sha256"] = hashlib.sha256((output / "selected.json").read_bytes()).hexdigest()
        checkpoint_report()

        ledger.start_phase("test", 840)
        untrained = EvidenceController(seed=seed)
        for spec in scenario_splits()["test"]:
            policies = ["fixed_llm", "untrained_controller", "trained_controller"]
            random.Random(spec.seed + sum(map(ord, spec.variant + spec.fault))).shuffle(policies)
            for policy in policies:
                controller = None if policy == "fixed_llm" else untrained if policy == "untrained_controller" else chosen
                report["test"].append(episode(spec, policy, controller))
                checkpoint_report()
        report["comparison"] = comparison_table(report["test"])
        report["status"] = "complete"
    except Exception as exc:
        report["status"] = "incomplete"
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        checkpoint_report()
        raise
    finally:
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        checkpoint_report()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transport", choices=["openenv", "direct"], default="openenv")
    parser.add_argument("--max-live-calls", type=int, default=1500)
    parser.add_argument("--train-episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.max_live_calls <= 0:
        parser.error("Call cap must be positive")
    run_pilot(args.output, DeepInfraClient.from_env(), transport=args.transport,
              max_live_calls=args.max_live_calls, train_episodes=args.train_episodes, seed=args.seed)


if __name__ == "__main__":
    main()
