"""Parity, isolation, validation, and real WebSocket-client integration tests."""

import unittest

from pydantic import ValidationError

from ..application import FAULTS, SCENARIO_VARIANTS
from ..controller import investigate_controlled
from ..environment import InvestigationEnv
from ..investigator import investigate
from ..llm_investigator import investigate_llm
from ..test_llm import FakeClient, reply
from .client import InvestigatorBridge, ServiceDeskClient
from .environment import ServiceDeskEnvironment
from .models import InvestigationAction, InvestigationReset
from .runtime import local_server


class WrapperTests(unittest.TestCase):
    def test_direct_wrapper_parity_across_faults_and_seeds(self):
        for fault in (*FAULTS, "healthy"):
            for seed in (0, 7, 19):
                with self.subTest(fault=fault, seed=seed):
                    local = InvestigationEnv()
                    initial = local.reset(seed, fault)
                    investigate(local, initial)
                    wrapper = ServiceDeskEnvironment(fault=fault)
                    self.assertEqual(wrapper.reset(seed=seed).payload, initial)
                    for step in local.trajectory():
                        actual = wrapper.step(InvestigationAction.model_validate(step["action"]))
                        self.assertEqual(actual.payload, step["observation"])
                        self.assertEqual(actual.reward, step["reward"])
                        self.assertEqual(actual.done, step["done"])
                        self.assertEqual(actual.info, step["info"])
                    self.assertEqual(wrapper.state.cost, local.evaluator_summary()["cost"])
                    self.assertEqual(wrapper.state.total_reward, local.evaluator_summary()["return"])
                    self.assertEqual(wrapper.reset(seed=seed).payload, initial)
                    self.assertEqual(wrapper.state.step_count, 0)

    def test_action_and_reset_schemas_reject_invalid_arguments(self):
        invalid = [{"tool": "inspect"}, {"tool": "inspect", "artifact": "secrets"},
                   {"tool": "repair", "name": "grant_everyone"},
                   {"tool": "verify", "diagnosis": "healthy"}]
        for action in invalid:
            with self.subTest(action=action), self.assertRaises(ValidationError):
                InvestigationAction.model_validate(action)
        with self.assertRaises(ValidationError):
            InvestigationReset(seed=7, fault="role_mapping")
        with self.assertRaises(ValidationError):
            InvestigationReset(seed=7, variant="retry_depth")

    def test_scenario_variant_parity_without_exposing_selection(self):
        for variant in SCENARIO_VARIANTS:
            for fault in (*FAULTS, "healthy"):
                with self.subTest(variant=variant, fault=fault):
                    local = InvestigationEnv()
                    initial = local.reset(19, fault, variant)
                    investigate(local, initial)
                    wrapper = ServiceDeskEnvironment(fault=fault, variant=variant)
                    self.assertEqual(wrapper.reset(seed=19).payload, initial)
                    for step in local.trajectory():
                        actual = wrapper.step(InvestigationAction.model_validate(step["action"]))
                        self.assertEqual(actual.payload, step["observation"])
                    self.assertNotIn("variant", wrapper.state.model_dump())

    def test_public_state_contains_only_progress(self):
        wrapper = ServiceDeskEnvironment(fault="identity_mapping")
        wrapper.reset(seed=7)
        state = wrapper.state.model_dump()
        self.assertEqual(set(state), {"episode_id", "step_count", "budget_remaining",
                                      "cost", "total_reward", "done"})
        wrapper.state.budget_remaining = 0
        self.assertEqual(wrapper.state.budget_remaining, 24)

    def test_budget_and_invalid_evidence_preserve_local_semantics(self):
        local = InvestigationEnv(budget=1)
        local.reset(7, "role_mapping")
        wrapper = ServiceDeskEnvironment(budget=1, fault="role_mapping")
        wrapper.reset(seed=7)
        invalid = InvestigationAction(tool="finish", diagnosis="role_mapping", evidence=["E999"])
        self.assertIsNotNone(wrapper.step(invalid).action_error)
        self.assertEqual(wrapper.state.step_count, 0)
        action = {"tool": "verify"}
        expected, reward, done, info = local.step(action)
        actual = wrapper.step(InvestigationAction(**action))
        self.assertEqual((actual.payload, actual.reward, actual.done, actual.info),
                         (expected, reward, done, info))
        with self.assertRaises(RuntimeError):
            wrapper.step(InvestigationAction(tool="verify"))


class WebSocketTests(unittest.TestCase):
    def test_evidence_summary_controller_through_real_client_without_api(self):
        from ..controller_experiment import run_prepared_episode, scenario_splits
        from ..evidence_controller import EvidenceController
        from ..test_evidence_controller import SequenceClient, summary
        spec = next(s for s in scenario_splits()["train"] if s.fault == "healthy")
        model = SequenceClient([reply({"tool": "verify"}), summary(),
                                reply({"tool": "finish", "diagnosis": "healthy", "evidence": ["E1"]})])
        row = run_prepared_episode(spec, model, "untrained_controller", EvidenceController(),
                                   evidence_aware=True, transport="openenv")
        self.assertTrue(row["metrics"]["success"])
        self.assertEqual(row["metrics"]["completed_calls"], 3)
        self.assertAlmostEqual(row["controller_return_v2"], 3.79)

    def test_controller_direct_tools_and_llm_through_variant_sessions(self):
        from ..test_controller import ScriptedChoices
        for variant in ("combined_request", "retry_depth"):
            model = FakeClient([reply({"tool": "repair", "name": "use_directory_identity"}),
                                reply({"tool": "finish", "diagnosis": "identity_mapping", "evidence": ["E1", "E2"]})])
            with self.subTest(variant=variant), local_server(fault="identity_mapping", variant=variant) as url:
                with ServiceDeskClient(base_url=url).sync() as client:
                    env = InvestigatorBridge(client)
                    result = investigate_controlled(env, env.reset(211), model,
                        ScriptedChoices(["inspect_trace", "inspect_directory", "ask_llm", "verify", "ask_llm"]))
                    self.assertTrue(result["outcome"]["success"])
                    self.assertEqual(result["model_calls"], 2)
                    self.assertAlmostEqual(result["controller_return_v2"], 3.61)
                    self.assertEqual(client.state().cost, 7)

    def test_scripted_full_trajectory_parity_through_real_client(self):
        for fault in (*FAULTS, "healthy"):
            with self.subTest(fault=fault), local_server(fault=fault) as url:
                with ServiceDeskClient(base_url=url).sync() as client:
                    remote = InvestigatorBridge(client)
                    local = InvestigationEnv()
                    initial = local.reset(7, fault)
                    self.assertEqual(remote.reset(7), initial)
                    self.assertEqual(investigate(remote, initial), investigate(local, initial))
                    self.assertEqual(remote.trajectory(), local.trajectory())
                    self.assertEqual(client.state().cost, local.evaluator_summary()["cost"])
                    self.assertEqual(remote.reset(7), initial)
                    self.assertEqual(client.state().step_count, 0)

    def test_two_sessions_have_separate_repairs_and_evidence(self):
        with local_server(fault="role_mapping") as url:
            with ServiceDeskClient(base_url=url).sync() as first_client:
                with ServiceDeskClient(base_url=url).sync() as second_client:
                    first, second = InvestigatorBridge(first_client), InvestigatorBridge(second_client)
                    first.reset(7)
                    second.reset(7)
                    self.assertNotEqual(first_client.state().episode_id, second_client.state().episode_id)
                    first.step({"tool": "repair", "name": "preserve_requested_role"})
                    self.assertTrue(first.step({"tool": "verify"})[0]["result"]["passed"])
                    self.assertFalse(second.step({"tool": "verify"})[0]["result"]["passed"])
                    with self.assertRaises(ValueError):
                        second.step({"tool": "finish", "diagnosis": "role_mapping", "evidence": ["E2"]})
                    # Invalid evidence does not break the remote session.
                    self.assertEqual(second_client.state().step_count, 1)
                    second.step({"tool": "repair", "name": "preserve_requested_role"})
                    self.assertTrue(second.step({"tool": "verify"})[0]["result"]["passed"])

    def test_offline_llm_uses_same_bridge_and_protocol(self):
        model = FakeClient([reply(action) for action in [
            {"tool": "inspect", "artifact": "trace"},
            {"tool": "repair", "name": "verify_before_closing"},
            {"tool": "verify"},
            {"tool": "finish", "diagnosis": "premature_close", "evidence": ["E1", "E3"]},
        ]])
        with local_server(fault="premature_close") as url:
            with ServiceDeskClient(base_url=url).sync() as client:
                env = InvestigatorBridge(client)
                result = investigate_llm(env, env.reset(7), model)
                self.assertTrue(result["outcome"]["success"])
                self.assertEqual(client.state().cost, 6)


if __name__ == "__main__":
    unittest.main()
