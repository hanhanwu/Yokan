"""Offline evidence representation, accounting, learner and run-budget checks."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from .batch import evaluate_episode
from .controller import CHOICES, PublicProgress
from .controller_experiment import run_prepared_episode, scenario_splits
from .controller_pilot import MeteredClient, ResourceLimit, training_schedule
from .environment import InvestigationEnv
from .evidence_controller import (EvidenceController, SUMMARY_FORMAT, encode_evidence,
                                  investigate_evidence_aware, parse_summary)
from .llm_investigator import ProviderError
from .test_llm import reply


def summary(evidence_id="E1", finding="Observed permissions need comparison with the request."):
    return json.dumps({"facts": [{"evidence_id": evidence_id, "finding": finding}], "open_questions": []})


class SequenceClient:
    model = "offline-evidence-model"
    def __init__(self, replies):
        self.replies = iter(replies)
        self.inputs = []
    def complete(self, messages, response_format=None):
        self.inputs.append((deepcopy(messages), deepcopy(response_format)))
        value = next(self.replies)
        if isinstance(value, Exception):
            raise value
        return {"content": value, "usage": {"total_tokens": 10}, "latency_seconds": 0, "finish_reason": "stop"}


class Choices(EvidenceController):
    def __init__(self, choices):
        super().__init__()
        self.sequence = iter(choices)
    def select(self, state, available, epsilon=0):
        return next(self.sequence)


class EvidenceTests(unittest.TestCase):
    def test_summary_references_must_exist_and_shapes_are_bounded(self):
        self.assertEqual(parse_summary(summary(), {"E1"})["facts"][0]["evidence_id"], "E1")
        for text in (summary("E999"), "bad", '{"facts":[],"open_questions":[]}',
                     summary(finding=""), summary(finding="x" * 501)):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_summary(text, {"E1"})

    def test_evidence_contents_change_features_and_identifiers_do_not(self):
        progress = PublicProgress(InvestigationEnv().reset(7)).features()
        one = json.loads(summary(finding="employee-1234 has viewer access; request needs editor"))
        two = json.loads(summary(finding="employee-9876 has viewer access; request needs editor"))
        self.assertEqual(encode_evidence(progress, one), encode_evidence(progress, two))
        two["facts"][0]["finding"] = "Backend returned failure; adapter reported success"
        self.assertNotEqual(encode_evidence(progress, one), encode_evidence(progress, two))
        two["facts"][0]["evidence_id"] = "E99"
        self.assertEqual(encode_evidence(progress, two), encode_evidence(progress, {**two}))

    def test_direct_tool_summary_cost_and_terminal_reward_match_rescoring(self):
        env = InvestigationEnv()
        initial = env.reset(7, "healthy")
        client = SequenceClient([summary(), reply({"tool": "finish", "diagnosis": "healthy", "evidence": ["E1"]})])
        detail = investigate_evidence_aware(env, initial, client, Choices(["verify", "ask_llm"]))
        self.assertTrue(detail["outcome"]["success"])
        self.assertEqual(detail["model_calls"], 2)
        self.assertEqual(detail["summary_calls"], 1)
        self.assertEqual(client.inputs[0][1], SUMMARY_FORMAT)
        self.assertIsNone(client.inputs[1][1])
        self.assertAlmostEqual(detail["controller_return_v2"], 3.81)
        row = evaluate_episode(7, "healthy", 24, initial, detail, "offline", 0)
        self.assertAlmostEqual(row["scores"]["gated_cost_v2"], detail["controller_return_v2"])
        self.assertEqual(row["metrics"]["usage"]["total_tokens"], 20)
        serialized = json.dumps(client.inputs)
        self.assertNotIn("injected_fault", serialized)
        self.assertNotIn("initial_checks", serialized)

    def test_ask_action_and_summary_both_count_toward_call_limit(self):
        env = InvestigationEnv()
        client = SequenceClient([reply({"tool": "inspect", "artifact": "trace"}), summary()])
        detail = investigate_evidence_aware(env, env.reset(7), client, EvidenceController(), max_calls=2)
        self.assertEqual(detail["outcome"]["termination"], "model_call_limit")
        self.assertEqual(detail["model_calls"], 2)
        self.assertEqual(detail["summary_calls"], 1)
        self.assertAlmostEqual(detail["controller_return_v2"], -1.09)

    def test_bad_summary_is_logged_as_failure_without_uncharged_retries(self):
        env = InvestigationEnv()
        detail = investigate_evidence_aware(env, env.reset(7), SequenceClient([summary("E999")]),
                                           Choices(["inspect_trace"]))
        self.assertEqual(detail["outcome"]["termination"], "invalid_summary")
        self.assertIn("validation_error", detail["turns"][0])
        self.assertEqual(detail["model_calls"], 1)
        self.assertAlmostEqual(detail["controller_return_v2"], -1.07)

    def test_summary_provider_failure_censors_episode_and_blocks_updates(self):
        env = InvestigationEnv()
        detail = investigate_evidence_aware(env, env.reset(7), SequenceClient([ProviderError("Offline")]),
                                           Choices(["inspect_trace"]))
        self.assertEqual(detail["attempted_calls"], 1)
        self.assertIsNone(detail["controller_return_v2"])
        policy = EvidenceController()
        self.assertFalse(policy.learn_episode(detail))
        self.assertEqual(policy.updates, 0)

    def test_linear_td_update_checkpoint_and_frozen_predictions(self):
        policy = EvidenceController(seed=7, alpha=.5)
        state = {"0": 1.0, "5": .5}
        detail = {"outcome": {"termination": "submitted"}, "controller_steps": [
            {"state": state, "choice": "verify", "reward_v2": 2, "done": True,
             "next_state": state, "available_next": []}]}
        self.assertTrue(policy.learn_episode(detail))
        self.assertEqual(policy.weights[CHOICES.index("verify")][0], 1)
        before = policy.checkpoint()
        self.assertEqual(policy.select(state, ["ask_llm", "verify"]), "verify")
        self.assertEqual(before, policy.checkpoint())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"policy.json"
            policy.save(path)
            loaded = EvidenceController.load(path)
            self.assertEqual(loaded.checkpoint(), policy.checkpoint())

    def test_real_episode_harness_uses_summary_aware_reward_and_split_guard(self):
        spec = next(s for s in scenario_splits()["train"] if s.fault == "healthy")
        client = SequenceClient([reply({"tool": "verify"}), summary(),
                                 reply({"tool": "finish", "diagnosis": "healthy", "evidence": ["E1"]})])
        policy = EvidenceController()
        row = run_prepared_episode(spec, client, "trained_controller", policy, learn=True,
                                   transport="direct", evidence_aware=True)
        self.assertTrue(row["training_update"])
        self.assertTrue(row["metrics"]["success"])
        self.assertEqual(row["metrics"]["completed_calls"], 3)
        self.assertEqual(policy.training_episodes, 1)

    def test_meter_counts_failed_attempts_and_reserves_full_episode(self):
        with tempfile.TemporaryDirectory() as directory:
            client = MeteredClient(SequenceClient([ProviderError("Offline"), "{}"]), 2, Path(directory)/"calls.jsonl")
            client.start_phase("train", 2)
            self.assertFalse(client.can_start_episode(14))
            with self.assertRaises(ProviderError):
                client.complete([])
            client.complete([], response_format=SUMMARY_FORMAT)
            with self.assertRaises(ResourceLimit):
                client.complete([])
            logs = [json.loads(line) for line in client.path.read_text().splitlines()]
            self.assertEqual(len(logs), 2)
            self.assertEqual(logs[0]["status"], "provider_error")
            self.assertEqual(logs[1]["kind"], "evidence_summary")

    def test_schedule_covers_each_training_variant_fault_twice_without_holdouts(self):
        schedule = training_schedule()
        self.assertEqual(len(schedule), 30)
        self.assertEqual({s.seed for s in schedule}, {11, 23})
        counts = {}
        for spec in schedule:
            self.assertEqual(spec.split, "train")
            counts[spec.variant, spec.fault] = counts.get((spec.variant, spec.fault), 0) + 1
        self.assertEqual(len(counts), 15)
        self.assertTrue(all(count == 2 for count in counts.values()))


if __name__ == "__main__":
    unittest.main()
