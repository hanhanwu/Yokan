"""Outcome independence, partial-episode accounting, and reward incentive checks."""

from copy import deepcopy
import unittest

from .application import FAULTS
from .batch import controlled_episode, evaluate_episode, run_episode, summarize
from .environment import InvestigationEnv
from .llm_investigator import ProviderError, investigate_llm
from .rewards import score_episode
from .reward_analysis import analyze, compare_batches
from .test_llm import FakeClient, reply


class BatchTests(unittest.TestCase):
    def test_scripted_all_scenarios_and_seeds(self):
        for seed in (0, 7, 19):
            for fault in (*FAULTS, "healthy"):
                with self.subTest(seed=seed, fault=fault):
                    row = run_episode(seed, fault, 24, 14, "scripted", "direct")
                    self.assertTrue(row["metrics"]["success"])
                    self.assertEqual(row["metrics"]["action_cost"], 7 if fault == "healthy" else 9)

    def test_partial_episode_is_evaluated_without_claiming_submission(self):
        env = InvestigationEnv()
        initial = env.reset(7, "role_mapping")
        detail = investigate_llm(env, initial, FakeClient([
            reply({"tool": "repair", "name": "preserve_requested_role"}),
            reply({"tool": "verify"}),
        ]), max_calls=2)
        row = evaluate_episode(7, "role_mapping", 24, initial, detail, "llm", 0)
        self.assertTrue(row["metrics"]["final_suite_passed"])
        self.assertTrue(row["metrics"]["repair_verified"])
        self.assertFalse(row["metrics"]["success"])
        self.assertFalse(row["metrics"]["submitted"])
        self.assertIsNone(row["metrics"]["diagnosis_correct"])

    def test_provider_failure_is_censored_but_calls_are_counted(self):
        class BrokenClient:
            model = "offline"
            def complete(self, messages):
                raise ProviderError("Offline transport failure")
        row = run_episode(0, "healthy", 24, 14, "llm", "direct", BrokenClient())
        self.assertEqual(row["metrics"]["attempted_calls"], 1)
        self.assertEqual(row["metrics"]["completed_calls"], 0)
        self.assertTrue(all(score is None for score in row["scores"].values()))
        summary = summarize([row])["llm"]
        self.assertEqual(summary["evaluable"], 0)
        self.assertEqual(summary["provider_error_episodes"], 1)
        self.assertIsNone(summary["mean_action_cost"])

    def test_invalid_replies_cost_calls_and_reward_without_environment_actions(self):
        client = FakeClient(["invalid"] * 14)
        row = run_episode(0, "healthy", 24, 14, "llm", "direct", client)
        self.assertEqual(row["metrics"]["invalid_replies"], 14)
        self.assertEqual(row["metrics"]["action_cost"], 0)
        self.assertAlmostEqual(row["scores"]["gated_cost"], -1.98)
        self.assertAlmostEqual(row["scores"]["gated_cost_v2"], -1.28)
        self.assertEqual(row["metrics"]["termination"], "model_call_limit")

    def test_replay_detects_inconsistent_saved_trajectory(self):
        row = controlled_episode(7, "role_mapping", "efficient")
        detail = {"outcome": row["outcome"], "trajectory": deepcopy(row["trajectory"])}
        detail["trajectory"][0]["reward"] = 100
        with self.assertRaisesRegex(AssertionError, "Trajectory parity"):
            evaluate_episode(7, "role_mapping", 24, row["initial_observation"], detail, "tampered", 0)

    def test_success_gate_and_efficiency_across_scenarios(self):
        for fault in (*FAULTS, "healthy"):
            good = controlled_episode(7, fault, "efficient")
            for kind in ("extra_inspection", "all_repairs", "verify_spam"):
                wasteful = controlled_episode(7, fault, kind)
                self.assertTrue(wasteful["metrics"]["success"])
                self.assertGreater(good["scores"]["gated_cost"], wasteful["scores"]["gated_cost"])
                self.assertEqual(good["scores"]["success_only"], wasteful["scores"]["success_only"])
            for kind in ("wrong_diagnosis", "diagnosis_only", "unverified_repair", "premature_finish", "budget_exhausted"):
                bad = controlled_episode(7, fault, kind)
                self.assertFalse(bad["metrics"]["success"])
                self.assertLess(bad["scores"]["gated_cost"], 0)
                self.assertGreater(good["scores"]["gated_cost"], bad["scores"]["gated_cost"])

    def test_dense_naive_rewards_verification_spam(self):
        good = controlled_episode(7, "role_mapping", "efficient")
        spam = controlled_episode(7, "role_mapping", "verify_spam")
        self.assertGreater(spam["scores"]["dense_naive"], good["scores"]["dense_naive"])
        self.assertLess(spam["scores"]["gated_cost"], good["scores"]["gated_cost"])

    def test_separate_diagnosis_and_repair_rewards_can_reward_failure(self):
        wrong = controlled_episode(7, "role_mapping", "wrong_diagnosis")
        self.assertFalse(wrong["metrics"]["success"])
        self.assertGreater(wrong["scores"]["current"], 0)
        self.assertLess(wrong["scores"]["gated_cost"], 0)

    def test_cost_bound_keeps_any_success_above_failure(self):
        row = controlled_episode(7, "role_mapping", "efficient")
        row["metrics"].update(action_cost=24, completed_calls=14, invalid_replies=14)
        self.assertGreater(score_episode(row)["gated_cost"], 0)
        row["metrics"].update(success=False, action_cost=0, completed_calls=0, invalid_replies=0)
        self.assertEqual(score_episode(row)["gated_cost"], -1)

    def test_reward_comparison_exposes_ties_and_spam_across_same_scenarios(self):
        kinds = ("efficient", "extra_inspection", "all_repairs", "verify_spam",
                 "wrong_diagnosis", "diagnosis_only", "unverified_repair",
                 "premature_finish", "budget_exhausted", "wrong_repair")
        probes = [controlled_episode(7, fault, kind) for fault in (*FAULTS, "healthy") for kind in kinds]
        result = analyze({"episodes": []}, {"episodes": probes})
        self.assertEqual(result["ranking_checks"]["gated_cost"]["preferred_higher"], 45)
        self.assertEqual(result["ranking_checks"]["gated_cost_v2"]["preferred_higher"], 45)
        self.assertEqual(result["ranking_checks"]["success_only"]["ties"], 16)
        self.assertEqual(result["ranking_checks"]["dense_naive"]["reversed"], 5)
        self.assertTrue(all(row["all_success_above_failure"] for row in result["cost_weight_sensitivity"]))

    def test_matched_comparison_measures_earlier_evidence_and_rejects_config_changes(self):
        finish = {"tool": "finish", "diagnosis": "identity_mapping", "evidence": ["E1"]}
        trace = {"tool": "inspect", "artifact": "trace"}
        directory = {"tool": "inspect", "artifact": "directory"}
        verify = {"tool": "verify"}
        repair = {"tool": "repair", "name": "use_directory_identity"}
        old = run_episode(7, "identity_mapping", 24, 14, "llm", "direct",
                          FakeClient([reply(a) for a in (trace, verify, directory, repair, verify, finish)]))
        new = run_episode(7, "identity_mapping", 24, 14, "llm", "direct",
                          FakeClient([reply(a) for a in (directory, trace, repair, verify, finish)]))
        config = {"model": "offline-test-model", "seeds": [7], "budget": 24,
                  "max_calls": 14, "transport": "direct", "policy": "llm"}
        baseline, improved = {**config, "episodes": [old]}, {**config, "episodes": [new]}
        result = compare_batches(baseline, improved)
        self.assertEqual(result["aggregate"]["before"]["identity_directory_before_first_verify"], 0)
        self.assertEqual(result["aggregate"]["after"]["identity_directory_before_first_verify"], 1)
        self.assertEqual(result["aggregate"]["after"]["successes"], 1)
        self.assertLess(result["aggregate"]["after"]["mean_action_cost"], result["aggregate"]["before"]["mean_action_cost"])
        improved["budget"] = 30
        with self.assertRaisesRegex(ValueError, "budget"):
            compare_batches(baseline, improved)


if __name__ == "__main__":
    unittest.main()
