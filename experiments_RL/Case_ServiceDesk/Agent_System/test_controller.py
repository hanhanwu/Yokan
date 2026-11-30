"""Preparation tests use synthetic completions only; no live training experiment."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from .application import FAULTS, SCENARIO_VARIANTS, ServiceDeskAgent, evaluate_run, make_scenario, verify_repair
from .batch import evaluate_episode
from .controller import CHOICES, PublicProgress, TabularController, investigate_controlled
from .controller_experiment import (EpisodeSpec, comparison_table, preparation_manifest,
                                    run_prepared_episode, scenario_splits, validation_rank)
from .environment import InvestigationEnv, REPAIRS
from .investigator import investigate
from .llm_investigator import ProviderError, investigate_llm
from .test_llm import FakeClient, reply


class ScriptedChoices:
    """Test fixture, never an RL result or a fallback inside the investigator."""
    def __init__(self, choices):
        self.choices = iter(choices)
    def select(self, features, available, epsilon=0):
        return next(self.choices)


class ScenarioTests(unittest.TestCase):
    def test_all_variants_keep_faults_active_and_repairs_independently_verified(self):
        for variant in SCENARIO_VARIANTS:
            for seed in (0, 7, 19):
                for fault in (*FAULTS, "healthy"):
                    with self.subTest(variant=variant, seed=seed, fault=fault):
                        scenario = make_scenario(seed, fault, variant)
                        initial_ok = all(evaluate_run(scenario, ServiceDeskAgent(scenario).process()).values())
                        self.assertEqual(initial_ok, fault == "healthy")
                        self.assertEqual(verify_repair(scenario, scenario.config)["passed"], fault == "healthy")
                        env = InvestigationEnv()
                        initial = env.reset(seed, fault, variant)
                        self.assertNotIn("variant", initial)
                        self.assertNotIn("seed", initial)
                        self.assertNotIn("injected_fault", initial)
                        self.assertTrue(investigate(env, initial)["success"])
                        self.assertEqual(env.reset(seed, fault, variant), initial)

    def test_variants_change_request_semantics_directory_shape_and_retry_timing(self):
        base = make_scenario(7, "healthy")
        alternate = make_scenario(7, "healthy", "alternate_requester")
        self.assertNotEqual(alternate.request["email"], base.request["email"])
        self.assertEqual(make_scenario(7, "healthy", "viewer_request").request["role"], "viewer")
        renamed = make_scenario(7, "healthy", "renamed_directory")
        self.assertEqual(len(renamed.directory), 5)
        self.assertTrue(set(base.directory).isdisjoint(renamed.directory))
        self.assertEqual(len(verify_repair(renamed, renamed.config)["cases"]), 21)
        retry = make_scenario(7, "healthy", "retry_depth")
        attempts = [event["result"]["success"] for event in ServiceDeskAgent(retry).process().trace
                    if event["tool"] == "permissions.backend_grant"]
        self.assertEqual(attempts, [False, False, True])
        with self.assertRaises(ValueError):
            make_scenario(7, "healthy", "unknown")

    def test_frozen_splits_are_disjoint_and_balanced(self):
        splits = scenario_splits()
        self.assertEqual({name: len(specs) for name, specs in splits.items()},
                         {"train": 60, "validation": 10, "test": 20})
        for name, specs in splits.items():
            self.assertEqual(len({spec.key for spec in specs}), len(specs))
            self.assertEqual({spec.fault for spec in specs}, {*FAULTS, "healthy"})
            for other, other_specs in splits.items():
                if name != other:
                    self.assertTrue({s.seed for s in specs}.isdisjoint(s.seed for s in other_specs))
                    self.assertTrue({s.variant for s in specs}.isdisjoint(s.variant for s in other_specs))
        manifest = preparation_manifest()
        self.assertEqual(manifest["status"], "prepared_not_trained")
        self.assertEqual(manifest["live_calls"], 0)


class ControllerTests(unittest.TestCase):
    def test_features_depend_on_public_progress_not_metadata_or_private_labels(self):
        initial = InvestigationEnv().reset(7, "identity_mapping")
        changed = deepcopy(initial)
        changed.update(injected_fault="healthy", seed=999, variant="retry_depth")
        changed["request"]["email"] = "different@example.test"
        changed["request"]["ticket"] = "DIFFERENT"
        self.assertEqual(PublicProgress(initial).features(), PublicProgress(changed).features())
        progress = PublicProgress(initial)
        self.assertNotIn("identity_mapping", json.dumps(progress.features()))
        progress.observe({"tool": "verify"}, {"budget_remaining": 21, "result": {"passed": True}})
        self.assertEqual(progress.verification, "passed")
        progress.observe({"tool": "repair", "name": "use_directory_identity"}, {"budget_remaining": 19})
        self.assertEqual(progress.verification, "none")

    def test_untrained_controller_has_exact_fixed_llm_protocol_and_reward_parity(self):
        for fault in (*FAULTS, "healthy"):
            actions = [{"tool": "inspect", "artifact": "trace"},
                       {"tool": "inspect", "artifact": "directory"}]
            if fault != "healthy":
                actions.append({"tool": "repair", "name": dict(zip(FAULTS, REPAIRS))[fault]})
            actions += [{"tool": "verify"}, {"tool": "finish", "diagnosis": fault, "evidence": ["E1"]}]
            original_client, controlled_client = (FakeClient([reply(a) for a in actions]) for _ in range(2))
            original, controlled = InvestigationEnv(), InvestigationEnv()
            baseline = investigate_llm(original, original.reset(7, fault), original_client)
            controller = TabularController()
            checkpoint = controller.checkpoint()
            detail = investigate_controlled(controlled, controlled.reset(7, fault), controlled_client, controller)
            self.assertEqual(original_client.inputs, controlled_client.inputs)
            self.assertEqual(baseline["trajectory"], detail["trajectory"])
            self.assertEqual(baseline["outcome"], detail["outcome"])
            self.assertEqual(controller.checkpoint(), checkpoint)
            row = evaluate_episode(7, fault, 24, original.reset(7, fault), detail, "test", 0)
            self.assertAlmostEqual(detail["controller_return_v2"], row["scores"]["gated_cost_v2"])

    def test_direct_tools_feed_real_evidence_to_llm_without_calling_model(self):
        env = InvestigationEnv()
        initial = env.reset(7, "identity_mapping")
        client = FakeClient([reply({"tool": "repair", "name": "use_directory_identity"}),
                             reply({"tool": "finish", "diagnosis": "identity_mapping", "evidence": ["E1", "E2", "E4"]})])
        detail = investigate_controlled(env, initial, client,
                    ScriptedChoices(["inspect_trace", "inspect_directory", "ask_llm", "verify", "ask_llm"]))
        self.assertTrue(detail["outcome"]["success"])
        self.assertEqual(detail["model_calls"], 2)
        self.assertEqual(env.evaluator_summary()["cost"], 7)
        self.assertAlmostEqual(detail["controller_return_v2"], 3.61)
        self.assertEqual(json.loads(client.inputs[0][-1]["content"])["action"],
                         {"tool": "inspect", "artifact": "directory"})
        for messages in client.inputs:
            self.assertNotIn("injected_fault", json.dumps(messages))
            self.assertNotIn("initial_checks", json.dumps(messages))

    def test_model_call_and_controller_decision_caps_have_terminal_failure_reward(self):
        env = InvestigationEnv()
        detail = investigate_controlled(env, env.reset(7), FakeClient(["bad", "bad"]),
                                          TabularController(), max_calls=2)
        self.assertEqual(detail["outcome"]["termination"], "model_call_limit")
        self.assertAlmostEqual(detail["controller_return_v2"], -1.04)
        env = InvestigationEnv()
        detail = investigate_controlled(env, env.reset(7), FakeClient([]),
                                          ScriptedChoices(["inspect_trace"]), max_decisions=1)
        self.assertEqual(detail["outcome"]["termination"], "controller_decision_limit")
        self.assertAlmostEqual(detail["controller_return_v2"], -1.05)
        self.assertTrue(detail["controller_steps"][-1]["done"])

    def test_budget_masks_and_zero_cost_submission(self):
        env = InvestigationEnv(budget=1)
        progress = PublicProgress(env.reset(7))
        self.assertNotIn("verify", progress.available(14))
        with self.assertRaisesRegex(ValueError, "unavailable"):
            investigate_controlled(env, env.reset(7), FakeClient([]), ScriptedChoices(["verify"]))
        env = InvestigationEnv(budget=3)
        detail = investigate_controlled(env, env.reset(7, "healthy"),
                    FakeClient([reply({"tool": "finish", "diagnosis": "healthy", "evidence": ["E1"]})]),
                    ScriptedChoices(["verify", "ask_llm"]))
        self.assertTrue(detail["outcome"]["success"])
        self.assertEqual(detail["outcome"]["budget_remaining"], 0)
        self.assertAlmostEqual(detail["controller_return_v2"], 3.83)

    def test_provider_interruption_censors_all_transitions_and_prevents_learning(self):
        class BrokenClient:
            model = "offline"
            def complete(self, messages):
                raise ProviderError("Offline transport failure")
        env = InvestigationEnv()
        detail = investigate_controlled(env, env.reset(7), BrokenClient(),
                    ScriptedChoices(["inspect_trace", "ask_llm"]))
        self.assertIsNone(detail["controller_return_v2"])
        self.assertTrue(all(step["reward_v2"] is None for step in detail["controller_steps"]))
        controller = TabularController()
        self.assertFalse(controller.learn_episode(detail))
        self.assertEqual(controller.updates, 0)

    def test_td_update_and_checkpoint_round_trip_with_exploration_state(self):
        # A single artificial transition checks the update equation, not a training run.
        controller = TabularController(seed=5, alpha=.5)
        state = PublicProgress(InvestigationEnv().reset(7)).features()
        artificial = {"outcome": {"termination": "submitted"}, "controller_steps": [
            {"state": state, "choice": "verify", "reward_v2": 2, "done": True,
             "next_state": state, "available_next": []}]}
        self.assertTrue(controller.learn_episode(artificial))
        self.assertEqual(controller.values(state)[CHOICES.index("verify")], 1)
        self.assertEqual(controller.select(state, ["verify", "ask_llm"]), "verify")
        controller.select(state, list(CHOICES), epsilon=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            controller.save(path)
            loaded = TabularController.load(path)
            self.assertEqual(loaded.select(state, list(CHOICES), epsilon=1),
                             controller.select(state, list(CHOICES), epsilon=1))
            data = json.loads(path.read_text())
            data["features"].append("hidden_fault")
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                TabularController.load(path)

    def test_split_guards_block_learning_and_exploration_on_held_out_scenarios(self):
        spec = scenario_splits()["test"][0]
        client = FakeClient([])
        for options in ({"learn": True}, {"epsilon": .1}):
            with self.assertRaisesRegex(ValueError, "frozen"):
                run_prepared_episode(spec, client, "trained_controller", TabularController(),
                                     transport="direct", **options)
        with self.assertRaisesRegex(ValueError, "checkpoint with learning updates"):
            run_prepared_episode(spec, client, "trained_controller", TabularController(), transport="direct")
        with self.assertRaisesRegex(ValueError, "frozen experiment split"):
            run_prepared_episode(EpisodeSpec("train", spec.variant, spec.seed, spec.fault), client,
                                 "trained_controller", TabularController(), transport="direct")
        self.assertEqual(client.inputs, [])

    def test_frozen_checkpoint_evaluation_replays_variant_and_preserves_weights(self):
        spec = next(s for s in scenario_splits()["test"] if s.fault == "healthy")
        client = FakeClient([reply({"tool": "verify"}), reply({"tool": "finish", "diagnosis": "healthy", "evidence": ["E1"]})])
        controller = TabularController()
        before = controller.checkpoint()
        row = run_prepared_episode(spec, client, "untrained_controller", controller, transport="direct")
        self.assertTrue(row["metrics"]["success"])
        self.assertEqual(controller.checkpoint(), before)
        self.assertFalse(row["training_update"])
        self.assertEqual(row["evaluator_variant"], "combined_request")
        self.assertEqual(len(row["final_verification"]["cases"]), 21)

    def test_one_fake_episode_connects_reward_transitions_and_learner_without_artifacts(self):
        # Plumbing test only: no live client, campaign, or saved trained weights.
        spec = next(s for s in scenario_splits()["train"] if s.fault == "healthy")
        client = FakeClient([reply({"tool": "verify"}), reply({"tool": "finish", "diagnosis": "healthy", "evidence": ["E1"]})])
        controller = TabularController(alpha=.5)
        row = run_prepared_episode(spec, client, "trained_controller", controller, learn=True, transport="direct")
        self.assertTrue(row["training_update"])
        self.assertEqual(controller.updates, 2)
        self.assertEqual(controller.training_episodes, 1)
        self.assertAlmostEqual(row["controller_return_v2"], row["scores"]["gated_cost_v2"])

    def test_checkpoint_selection_uses_complete_validation_not_test(self):
        rows = []
        for spec in scenario_splits()["validation"]:
            rows.append({"split": "validation", "evaluator_variant": spec.variant,
                         "seed": spec.seed, "evaluator_fault": spec.fault,
                         "model": "offline", "budget": 24, "max_calls": 14, "max_decisions": 48,
                         "transport": "direct", "policy": "trained_controller",
                         "controller_checkpoint_sha256": "fake-test-checkpoint", "training_update": False,
                         "controller_updates_before": 1, "evaluation_epsilon": 0,
                         "metrics": {"termination": "submitted", "success": True,
                                     "action_cost": 8, "completed_calls": 5}})
        self.assertEqual(validation_rank(rows), (10, -8, -5))
        worse = deepcopy(rows)
        worse[0]["metrics"]["success"] = False
        self.assertGreater(validation_rank(rows), validation_rank(worse))
        rows[0]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "validation episodes"):
            validation_rank(rows)

    def test_comparison_requires_all_policies_on_same_complete_test_split(self):
        rows = []
        for spec in scenario_splits()["test"]:
            for policy in ("fixed_llm", "untrained_controller", "trained_controller"):
                rows.append({"policy": policy, "split": "test", "seed": spec.seed,
                    "evaluator_fault": spec.fault, "evaluator_variant": spec.variant,
                    "model": "offline", "budget": 24, "max_calls": 14, "max_decisions": 48,
                    "transport": "direct", "training_update": False,
                    "evaluation_epsilon": 0, "controller_checkpoint_sha256": "fake-test-" + policy,
                    "controller_updates_before": 1 if policy == "trained_controller" else 0,
                    "metrics": {"termination": "submitted", "success": True, "diagnosis_correct": True,
                        "repair_verified": True, "action_cost": 8, "completed_calls": 5,
                        "invalid_replies": 0, "usage": {"total_tokens": 100}},
                    "scores": {"gated_cost_v2": 3.5}})
        table = comparison_table(rows)
        self.assertEqual(table["matched_evaluable_scenarios"], 20)
        self.assertEqual(table["policies"]["trained_controller"]["successes"], 20)
        with self.assertRaisesRegex(ValueError, "entire frozen test split"):
            comparison_table(rows[:-1])
        swapped = deepcopy(rows)
        swapped[-1]["controller_checkpoint_sha256"] = "a-different-fake-checkpoint"
        with self.assertRaisesRegex(ValueError, "one frozen checkpoint"):
            comparison_table(swapped)
        rows[0]["metrics"]["termination"] = "provider_error"
        rows[0]["scores"]["gated_cost_v2"] = None
        table = comparison_table(rows)
        self.assertEqual(table["matched_evaluable_scenarios"], 19)
        self.assertEqual(table["censored_scenarios"], 1)
        self.assertEqual(table["policies"]["untrained_controller"]["evaluable"], 19)


if __name__ == "__main__":
    unittest.main()
