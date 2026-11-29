"""Behavioral checks for fault isolation, repair verification, and episode control."""

import json
import unittest

from .application import (FAULTS, ServiceDeskAgent, evaluate_run, make_scenario,
                          verify_repair)
from .environment import InvestigationEnv
from .investigator import investigate


class ServiceDeskTests(unittest.TestCase):
    def test_healthy_workflow_and_policy_regressions(self):
        scenario = make_scenario(7, "healthy")
        report = verify_repair(scenario, scenario.config)
        self.assertTrue(report["passed"])
        self.assertEqual(len(report["cases"]), 13)
        run = ServiceDeskAgent(scenario).process()
        attempts = [event for event in run.trace if event["tool"] == "permissions.backend_grant"]
        self.assertEqual([event["result"]["success"] for event in attempts], [False, True])

    def test_faults_fail_authoritative_checks(self):
        for fault in FAULTS:
            with self.subTest(fault=fault):
                scenario = make_scenario(7, fault)
                run = ServiceDeskAgent(scenario).process()
                self.assertFalse(all(evaluate_run(scenario, run).values()))
                self.assertFalse(verify_repair(scenario, scenario.config)["passed"])

    def test_baseline_repairs_all_faults_across_seeds(self):
        for seed in range(10):
            for fault in (*FAULTS, "healthy"):
                with self.subTest(seed=seed, fault=fault):
                    env = InvestigationEnv()
                    outcome = investigate(env, env.reset(seed, fault))
                    self.assertTrue(outcome["success"])
                    self.assertEqual(len(env.trajectory()), 5 if fault == "healthy" else 6)
                    self.assertEqual(env.evaluator_summary()["cost"], 7 if fault == "healthy" else 9)

    def test_wrong_repair_does_not_pass(self):
        env = InvestigationEnv()
        env.reset(1, "identity_mapping")
        observation, *_ = env.step({"tool": "inspect", "artifact": "trace"})
        env.step({"tool": "repair", "name": "propagate_backend_result"})
        verification, *_ = env.step({"tool": "verify"})
        self.assertFalse(verification["result"]["passed"])
        outcome, _, done, _ = env.step({"tool": "finish", "diagnosis": "identity_mapping",
                                       "evidence": [observation["evidence_id"]]})
        self.assertTrue(done)
        self.assertFalse(outcome["success"])

    def test_must_verify_after_repair(self):
        env = InvestigationEnv()
        env.reset(1, "role_mapping")
        observation, *_ = env.step({"tool": "inspect", "artifact": "trace"})
        env.step({"tool": "repair", "name": "preserve_requested_role"})
        outcome, *_ = env.step({"tool": "finish", "diagnosis": "role_mapping",
                               "evidence": [observation["evidence_id"]]})
        self.assertFalse(outcome["repair_verified"])

    def test_repair_invalidates_previous_verification(self):
        env = InvestigationEnv()
        env.reset(1, "role_mapping")
        env.step({"tool": "repair", "name": "preserve_requested_role"})
        evidence, *_ = env.step({"tool": "verify"})
        env.step({"tool": "repair", "name": "use_directory_identity"})
        outcome, *_ = env.step({"tool": "finish", "diagnosis": "role_mapping",
                               "evidence": [evidence["evidence_id"]]})
        self.assertFalse(outcome["repair_verified"])

    def test_diagnosis_and_repair_are_separate(self):
        env = InvestigationEnv()
        env.reset(1, "role_mapping")
        env.step({"tool": "repair", "name": "preserve_requested_role"})
        evidence, *_ = env.step({"tool": "verify"})
        outcome, *_ = env.step({"tool": "finish", "diagnosis": "identity_mapping",
                               "evidence": [evidence["evidence_id"]]})
        self.assertTrue(outcome["repair_verified"])
        self.assertFalse(outcome["diagnosis_correct"])
        self.assertFalse(outcome["success"])

    def test_reset_restores_fault_and_is_reproducible(self):
        env = InvestigationEnv()
        initial = env.reset(7, "identity_mapping")
        investigate(env, initial)
        self.assertEqual(initial, env.reset(7, "identity_mapping"))
        self.assertEqual(env.trajectory(), [])
        result, *_ = env.step({"tool": "verify"})
        self.assertFalse(result["result"]["passed"])

    def test_policy_observations_do_not_contain_injected_label(self):
        env = InvestigationEnv()
        initial = env.reset(7, "identity_mapping")
        trace, *_ = env.step({"tool": "inspect", "artifact": "trace"})
        # Diagnosis vocabulary is public; the selected label is evaluator-only.
        self.assertNotIn("injected_fault", json.dumps([initial, trace]))
        self.assertNotIn("seed", initial)

    def test_budget_invalid_actions_and_terminal_state(self):
        env = InvestigationEnv(budget=1)
        env.reset(7)
        with self.assertRaises(ValueError):
            env.step({"tool": "repair", "name": "grant_everyone"})
        self.assertEqual(env.trajectory(), [])
        observation, reward, done, info = env.step({"tool": "verify"})
        self.assertTrue(done)
        self.assertEqual(reward, 0)
        self.assertEqual(info["termination"], "budget_exhausted")
        self.assertEqual(observation["budget_remaining"], 1)
        with self.assertRaises(RuntimeError):
            env.step({"tool": "inspect", "artifact": "trace"})

    def test_finish_available_at_exact_budget_and_no_fabricated_evidence(self):
        env = InvestigationEnv(budget=1)
        env.reset(7, "identity_mapping")
        observation, _, done, _ = env.step({"tool": "inspect", "artifact": "trace"})
        self.assertFalse(done)
        with self.assertRaises(ValueError):
            env.step({"tool": "finish", "diagnosis": "identity_mapping", "evidence": ["E999"]})
        outcome, _, done, _ = env.step({"tool": "finish", "diagnosis": "identity_mapping",
                                       "evidence": [observation["evidence_id"]]})
        self.assertTrue(done)
        self.assertFalse(outcome["success"])

    def test_observations_and_trajectories_are_copies(self):
        env = InvestigationEnv()
        env.reset(7, "role_mapping")
        observation, *_ = env.step({"tool": "inspect", "artifact": "config"})
        observation["result"]["role_map"]["editor"] = "editor"
        history = env.trajectory()
        history.clear()
        result, *_ = env.step({"tool": "verify"})
        self.assertFalse(result["result"]["passed"])
        self.assertEqual(len(env.trajectory()), 2)


if __name__ == "__main__":
    unittest.main()
