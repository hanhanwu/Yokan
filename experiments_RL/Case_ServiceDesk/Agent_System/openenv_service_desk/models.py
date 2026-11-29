"""Public wire models. Private scenario labels are not part of this contract."""

from typing import Any, Literal

from openenv.core.env_server.types import Action, Observation, ResetRequest, State
from pydantic import ConfigDict, Field, model_validator


class InvestigationAction(Action):
    tool: Literal["inspect", "reproduce", "repair", "verify", "finish"]
    artifact: Literal["code", "config", "directory", "trace", "state"] | None = None
    name: Literal["use_directory_identity", "preserve_requested_role",
                  "propagate_backend_result", "verify_before_closing"] | None = None
    diagnosis: Literal["identity_mapping", "role_mapping", "adapter_success",
                       "premature_close", "healthy"] | None = None
    evidence: list[str] | None = None

    @model_validator(mode="after")
    def arguments_match_tool(self):
        required = {"inspect": {"artifact"}, "repair": {"name"},
                    "finish": {"diagnosis", "evidence"}}.get(self.tool, set())
        supplied = {key for key in ("artifact", "name", "diagnosis", "evidence")
                    if getattr(self, key) is not None}
        if supplied != required:
            raise ValueError(f"{self.tool} requires exactly these arguments: {sorted(required)}")
        return self

    def to_action(self):
        return self.model_dump(exclude_none=True, exclude={"metadata"})


class InvestigationObservation(Observation):
    payload: dict[str, Any] = Field(default_factory=dict)
    info: dict[str, Any] = Field(default_factory=dict)
    action_error: str | None = None


class InvestigationState(State):
    budget_remaining: int = 0
    cost: int = 0
    total_reward: float = 0.0
    done: bool = False


class InvestigationReset(ResetRequest):
    # The harness selects faults when constructing the server, never through a
    # policy-visible reset parameter or fault-bearing episode identifier.
    model_config = ConfigDict(extra="forbid")
