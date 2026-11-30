"""OpenEnv wrapper; application, rewards, and independent checks stay unchanged."""

from uuid import uuid4

from openenv.core.env_server.interfaces import Environment

from ..environment import InvestigationEnv
from .models import InvestigationAction, InvestigationObservation, InvestigationState


class ServiceDeskEnvironment(Environment):
    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self, budget=24, fault=None, variant="standard"):
        super().__init__()
        self._env = InvestigationEnv(budget)
        self._fault = fault
        self._variant = variant
        self._state = InvestigationState(budget_remaining=budget)

    def reset(self, seed=None, episode_id=None, **kwargs):
        if kwargs:
            raise ValueError("Only seed and episode_id are accepted by reset")
        initial = self._env.reset(seed=0 if seed is None else seed, fault=self._fault,
                                  variant=self._variant)
        self._state = InvestigationState(episode_id=episode_id or str(uuid4()),
                                         budget_remaining=initial["budget_remaining"])
        return InvestigationObservation(payload=initial, reward=0.0, done=False)

    def step(self, action: InvestigationAction, timeout_s=None, **kwargs):
        try:
            observation, reward, done, info = self._env.step(action.to_action())
        except ValueError as exc:
            # Keep the session usable after an invalid evidence reference, just
            # as the local environment lets the investigator correct its action.
            return InvestigationObservation(action_error=str(exc), reward=0.0,
                                             done=self._state.done)
        self._state.step_count += 1
        self._state.budget_remaining = observation["budget_remaining"]
        self._state.cost = self._env.budget - self._state.budget_remaining
        self._state.total_reward += reward
        self._state.done = done
        return InvestigationObservation(payload=observation, reward=reward, done=done, info=info)

    @property
    def state(self):
        # No directory, configuration, fault, seed, or evaluator summary here.
        return self._state.model_copy(deep=True)
