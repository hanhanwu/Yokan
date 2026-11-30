"""Offline checks: transport safety, bounded model loop, and real environment actions."""

from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from .environment import InvestigationEnv
from .llm_investigator import (DeepInfraClient, ProviderError, investigate_llm,
                               decision_response_format, load_settings, parse_decision)


class FakeClient:
    model = "offline-test-model"

    def __init__(self, replies):
        self.replies = iter(replies)
        self.inputs = []

    def complete(self, messages):
        self.inputs.append(deepcopy(messages))
        return {"content": next(self.replies), "usage": {"total_tokens": 10},
                "latency_seconds": 0, "finish_reason": "stop"}


def reply(action):
    return json.dumps({"action": action, "evidence_summary": "Observable evidence for this action."})


class LLMTests(unittest.TestCase):
    def test_complete_investigation_and_no_evaluator_metadata_in_prompt(self):
        client = FakeClient([reply(action) for action in [
            {"tool": "inspect", "artifact": "trace"},
            {"tool": "inspect", "artifact": "directory"},
            {"tool": "repair", "name": "preserve_requested_role"},
            {"tool": "reproduce"}, {"tool": "verify"},
            {"tool": "finish", "diagnosis": "role_mapping", "evidence": ["E1", "E2"]},
        ]])
        env = InvestigationEnv()
        result = investigate_llm(env, env.reset(7, "role_mapping"), client)
        self.assertTrue(result["outcome"]["success"])
        self.assertEqual(result["model_calls"], 6)
        self.assertEqual(env.evaluator_summary()["cost"], 9)
        for messages in client.inputs:
            serialized = json.dumps(messages)
            self.assertNotIn('injected_fault', serialized)
            self.assertNotIn('initial_checks', serialized)
            self.assertNotIn('diagnosis_correct', serialized)

    def test_malformed_replies_and_invalid_actions_are_bounded(self):
        client = FakeClient(["not JSON", reply({"tool": "inspect", "artifact": []}),
                             reply({"tool": "repair", "name": "grant_everyone"})])
        env = InvestigationEnv()
        result = investigate_llm(env, env.reset(7), client, max_calls=3)
        self.assertFalse(result["outcome"]["success"])
        self.assertEqual(result["outcome"]["termination"], "model_call_limit")
        self.assertEqual(env.evaluator_summary()["cost"], 0)
        self.assertEqual(len(result["turns"]), 3)
        self.assertTrue(all('validation_error' in turn for turn in result['turns']))

    def test_budget_exhaustion_stops_model_calls(self):
        client = FakeClient([reply({"tool": "verify"})])
        env = InvestigationEnv(budget=1)
        result = investigate_llm(env, env.reset(7), client)
        self.assertEqual(result["outcome"]["termination"], "budget_exhausted")
        self.assertEqual(len(client.inputs), 1)

    def test_provider_errors_preserve_partial_trajectory(self):
        client = FakeClient([reply({"tool": "inspect", "artifact": "trace"})])
        original = client.complete
        calls = []

        def complete(messages):
            calls.append(1)
            if len(calls) > 1:
                raise ProviderError("DeepInfra connection failed or timed out.")
            return original(messages)

        client.complete = complete
        env = InvestigationEnv()
        result = investigate_llm(env, env.reset(7), client)
        self.assertEqual(result["outcome"]["termination"], "provider_error")
        self.assertEqual(len(result["trajectory"]), 1)
        self.assertEqual(result["model_calls"], 1)
        self.assertEqual(result["attempted_calls"], 2)
        self.assertEqual(len(result["provider_errors"]), 1)

    def test_dotenv_is_literal_and_process_environment_takes_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("deepinfra_api_key='test-secret'\nLLM_MODEL='test/model' # comment\nIGNORED=$(whoami)\n")
            with patch.dict('os.environ', {}, clear=True):
                self.assertEqual(load_settings(path), ('test-secret', 'test/model'))
            with patch.dict('os.environ', {'DEEPINFRA_API_KEY': 'override', 'LLM_MODEL': 'other'}, clear=True):
                self.assertEqual(load_settings(path), ('override', 'other'))

    def test_no_secret_in_transport_errors(self):
        client = DeepInfraClient("test-secret", "test/model")
        error = HTTPError("https://api.deepinfra.com", 401, "test-secret", {}, io.BytesIO(b"test-secret"))
        with patch('experiments_RL.Case_ServiceDesk.Agent_System.llm_investigator.urlopen', side_effect=error):
            with self.assertRaises(ProviderError) as caught:
                client.complete([])
        self.assertIn("401", str(caught.exception))
        self.assertNotIn("test-secret", str(caught.exception))

    def test_transport_payload_and_usage_filter(self):
        data = {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                "usage": {"total_tokens": 12, "unexpected": "test-secret"}}
        response = io.BytesIO(json.dumps(data).encode())
        with patch('experiments_RL.Case_ServiceDesk.Agent_System.llm_investigator.urlopen', return_value=response) as send:
            result = DeepInfraClient("test-secret", "test/model").complete([{"role": "user", "content": "synthetic"}])
        request = send.call_args.args[0]
        self.assertEqual(request.get_header('Authorization'), 'Bearer test-secret')
        self.assertNotIn('test-secret', request.data.decode())
        payload = json.loads(request.data)
        self.assertEqual(payload['response_format'], decision_response_format())
        self.assertEqual(result['usage'], {'total_tokens': 12})

    def test_finish_requires_complete_envelope_and_valid_argument_types(self):
        action = {"tool": "finish", "diagnosis": "healthy", "evidence": ["E1"]}
        self.assertEqual(parse_decision(reply(action))["action"], action)
        bad = [json.dumps({"action": action}),
               json.dumps({"action": action, "evidence_summary": "   "}),
               reply({**action, "evidence": "E1"}),
               reply({**action, "evidence": [1]}),
               reply({**action, "artifact": "directory"}),
               reply({"tool": "verify", "name": "use_directory_identity"}),
               json.dumps({"action": action, "evidence_summary": "Evidence", "extra": True})]
        for content in bad:
            with self.subTest(content=content), self.assertRaises(ValueError):
                parse_decision(content)

    def test_bad_submission_never_executes_and_can_be_corrected(self):
        finish = {"tool": "finish", "diagnosis": "healthy", "evidence": ["E1"]}
        client = FakeClient([reply({"tool": "inspect", "artifact": "trace"}),
                             reply({"tool": "verify"}), json.dumps({"action": finish}), reply(finish)])
        env = InvestigationEnv()
        result = investigate_llm(env, env.reset(7, "healthy"), client)
        self.assertTrue(result["outcome"]["success"])
        self.assertEqual(len(result["trajectory"]), 3)
        self.assertEqual(result["model_calls"], 4)
        self.assertIn("validation_error", result["turns"][2])

    def test_schema_has_separate_complete_actions_and_required_summary(self):
        schema = decision_response_format()["json_schema"]
        self.assertTrue(schema["strict"])
        root = schema["schema"]
        self.assertFalse(root["additionalProperties"])
        self.assertEqual(set(root["required"]), {"action", "evidence_summary"})
        variants = root["properties"]["action"]["anyOf"]
        finish = next(v for v in variants if v["properties"]["tool"]["enum"] == ["finish"])
        self.assertEqual(set(finish["required"]), {"tool", "diagnosis", "evidence"})
        self.assertFalse(finish["additionalProperties"])


if __name__ == "__main__":
    unittest.main()
