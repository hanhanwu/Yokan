# Local OpenEnv prototype

This package exposes the existing investigation environment through **OpenEnv 0.15.0**. Application behavior, rewards, costs, fault injection, and independent verification are unchanged.

```text
Scripted or LLM investigator
  → InvestigatorBridge (existing reset/step interface)
  → typed ServiceDeskClient
  → local WebSocket server
  → ServiceDeskEnvironment
  → existing InvestigationEnv and evaluator
```

## Setup and run

From the repository root, create a separate environment and install the pinned integration dependency:

```bash
python3 -m venv experiments_RL/Case_ServiceDesk/Agent_System/.venv-openenv
source experiments_RL/Case_ServiceDesk/Agent_System/.venv-openenv/bin/activate
python -m pip install -r experiments_RL/Case_ServiceDesk/Agent_System/requirements-openenv.txt

# Starts temporary loopback servers, checks all four faults, then stops them:
python -m experiments_RL.Case_ServiceDesk.Agent_System.openenv_service_desk.demo

# One live DeepInfra investigation, using root .env settings (incurs API usage):
python -m experiments_RL.Case_ServiceDesk.Agent_System.openenv_service_desk.demo --policy llm --fault identity_mapping

# Original checks plus wrapper and real-client integration tests:
python -m unittest experiments_RL.Case_ServiceDesk.Agent_System.test_system experiments_RL.Case_ServiceDesk.Agent_System.test_llm experiments_RL.Case_ServiceDesk.Agent_System.openenv_service_desk.test_wrapper -v
```

Default outputs are git-ignored files in `Agent_System/runs/`: `openenv_scripted_seed7.json` and `openenv_llm_seed7.json`. Use `--seed`, `--fault`, or `--output` to control a run. Model outputs may differ between repeated calls even with the same simulator seed.

## Run the server and client separately

Start the server in one terminal with the integration virtual environment active:

```bash
python -m experiments_RL.Case_ServiceDesk.Agent_System.openenv_service_desk.server --port 8000 --fault identity_mapping
```

It binds only to `127.0.0.1`. Omit `--fault` to select scenarios from the reset seed. The experiment harness selects faults at server construction; reset requests accept only `seed` and `episode_id`.

Controller preparation also supports `--variant standard|alternate_requester|viewer_request|renamed_directory|combined_request|retry_depth` (default `standard`). The harness can pass `variant=` to `local_server()` or `ServiceDeskEnvironment()`; variant selection stays in server construction, outside policy reset requests/public state. Tests cover variant parity and controller direct-tool/LLM handoff using fake completions. No live training is started by the wrapper.

From another terminal with the same environment:

```python
from experiments_RL.Case_ServiceDesk.Agent_System.openenv_service_desk.client import (
    InvestigatorBridge, ServiceDeskClient,
)
from experiments_RL.Case_ServiceDesk.Agent_System.investigator import investigate

with ServiceDeskClient(base_url="http://127.0.0.1:8000").sync() as client:
    env = InvestigatorBridge(client)
    initial = env.reset(seed=7)
    outcome = investigate(env, initial)
    print(outcome)
    print(client.state())
```

The typed client also supports native async usage. `client.step(InvestigationAction(...))` returns an OpenEnv `StepResult`. Its observation contains the original tool response in `payload`, with reward and termination in the OpenEnv fields. The bridge converts this back into the tuple expected by our existing investigators and records the client-side trajectory.

## Validation and visibility

- Direct wrapper tests compare all five scenarios (four faults plus healthy) across seeds 0, 7, and 19.
- Real WebSocket tests compare full scripted trajectories for all five scenarios: observations, rewards, termination, and info. Reset must reproduce the initial observation and clear progress.
- Two concurrent clients are tested for independent configuration repairs, evidence IDs, and episode state.
- Public state includes only episode ID, step count, remaining budget, cumulative cost/reward, and termination. There is no evaluator-summary route. Evidence remains available through the same investigation actions.
- Invalid evidence references return a correctable action error; the bridge raises `ValueError` without recording or charging a step. Typed schemas reject invalid action shapes before dispatch.
- The demo keeps evaluator fault labels and local baseline summaries in its saved report, outside the model conversation. DeepInfra credentials are used by the investigator client, not passed through OpenEnv.

This is a local integration prototype. It adds no RL trainer, MCP interface, container deployment, authentication, or production sandbox. The scripted baseline's parity establishes transport equivalence on tested scenarios, not learned generalization.

Implementation follows OpenEnv's [environment contract](https://github.com/openenv/OpenEnv/blob/main/src/openenv/core/env_server/interfaces.py) and [client contract](https://github.com/openenv/OpenEnv/blob/main/src/openenv/core/env_client.py); installed 0.15.0 source was checked because the project API evolves.
