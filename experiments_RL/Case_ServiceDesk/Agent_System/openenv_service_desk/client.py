"""Typed OpenEnv client and a bridge for the existing investigator policies."""

from copy import deepcopy

from openenv.core import EnvClient
from openenv.core.client_types import StepResult

from .models import (InvestigationAction, InvestigationObservation, InvestigationReset,
                     InvestigationState)


class ServiceDeskClient(EnvClient[InvestigationAction, InvestigationObservation, InvestigationState]):
    def _step_payload(self, action):
        return action.model_dump(exclude_none=True)

    def _parse_result(self, payload):
        observation = InvestigationObservation.model_validate({
            **payload["observation"], "reward": payload.get("reward"),
            "done": payload.get("done", False),
        })
        return StepResult(observation=observation, reward=observation.reward,
                          done=observation.done, metadata=payload.get("metadata"))

    def _parse_state(self, payload):
        return InvestigationState.model_validate(payload)


class InvestigatorBridge:
    """Synchronous reset/step/trajectory API backed only by the remote client.

    Deliberately provides no evaluator_summary method or private server access.
    """

    def __init__(self, sync_client):
        self.client = sync_client
        self._history = []

    def reset(self, seed=0):
        request = InvestigationReset(seed=seed)
        result = self.client.reset(**request.model_dump(exclude_none=True))
        self._history = []
        return deepcopy(result.observation.payload)

    def step(self, action):
        result = self.client.step(InvestigationAction.model_validate(action))
        observation = result.observation
        if observation.action_error:
            raise ValueError(observation.action_error)
        reward = result.reward
        info = deepcopy(observation.info)
        payload = deepcopy(observation.payload)
        self._history.append({"step": len(self._history) + 1, "action": deepcopy(action),
                              "observation": payload, "reward": reward,
                              "done": result.done, "info": info})
        return deepcopy(payload), reward, result.done, deepcopy(info)

    def trajectory(self):
        return deepcopy(self._history)
