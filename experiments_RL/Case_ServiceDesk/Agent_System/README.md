# Service-desk reliability environment

A local, standard-library-only experiment with two roles:

- **Target application:** a deterministic enterprise agent processes access requests using directory, policy, approval, permission, and ticket tools.
- **Investigators:** a scripted baseline and a fixed LLM policy read evidence, diagnose a failure, apply a configuration repair, and verify the repaired workflow.

This implements the environment and investigator baselines, not RL training. The scripted demo is entirely local. The LLM investigator calls DeepInfra using the configured model. No real enterprise accounts are used. Python 3.10+ is required.

## Run

From the repository root:

```bash
python3 -m experiments_RL.Case_ServiceDesk.Agent_System.demo
python3 -m experiments_RL.Case_ServiceDesk.Agent_System.demo --fault adapter_success --seed 7 --output /tmp/service-desk-trajectory.json
python3 -m unittest experiments_RL.Case_ServiceDesk.Agent_System.test_system -v
python3 -m unittest experiments_RL.Case_ServiceDesk.Agent_System.test_llm -v
```

The demo runs all four faults by default. JSON output includes the initial policy observation, each action and response, evidence IDs, rewards, costs, and terminal outcome. The separate `evaluation` field contains the injected label for analysis; never feed that field to a policy.

## LLM investigator

Set `deepinfra_api_key` (or `DEEPINFRA_API_KEY`) and `LLM_MODEL` in the repository root `.env` or process environment. Process environment takes precedence. The loader reads literal assignments, including quoted values; it does not execute shell substitutions. Credentials are used only in the HTTPS authorization header, not model messages or reports. The root `.env` is git-ignored.

```bash
# One incident, then a four-fault comparison against the scripted baseline:
python3 -m experiments_RL.Case_ServiceDesk.Agent_System.llm_demo --fault identity_mapping
python3 -m experiments_RL.Case_ServiceDesk.Agent_System.llm_demo
```

- Each model response selects one action through a JSON protocol and provides a concise evidence summary. Native function-calling support is not required.
- Only public initial observations and tool responses enter the conversation. Fault labels, evaluator summaries, credentials, and private evaluator code are excluded. Synthetic target-agent code is available through `inspect code`.
- The model can choose among the same predefined repairs as the scripted baseline. It cannot execute generated code, access the filesystem, or modify verification logic through these tools.
- Default limits: 24 investigation-cost units, 14 model calls, 2,048 output tokens per call, and a 45-second request timeout. Invalid responses receive corrective feedback and consume a model call. There is no scripted fallback or automatic provider retry.
- Console output shows actions and evidence summaries. JSON results include per-call usage, latency, validation errors, environment trajectories, outcomes, and scripted comparison. Results are checkpointed after each episode under git-ignored `runs/llm_seed<seed>.json`; use `--output` to preserve separate runs.
- API failures stop the run with a sanitized error. Model-call exhaustion is recorded as truncation, not a successful submission. Exit code 1 means at least one episode failed or the provider stopped the run.
- API usage incurs DeepInfra charges. Investigation-cost units and provider token/cost usage are separate measures. The model is fixed; these calls do not update its weights.

The transport follows [DeepInfra's documented chat-completions endpoint](https://github.com/deepinfra/docs/blob/main/quickstart.mdx). TLS verification remains enabled, with a system CA bundle fallback for macOS Python installations missing their default certificate file.

## Application workflow

1. Resolve the employee through the directory.
2. Check eligibility and approval.
3. Grant the requested workspace role, retrying once after a transient backend failure.
4. Read permissions to verify the grant.
5. Complete the ticket only after verification; deny unapproved or ineligible requests.

All state is in memory. Each grant's first attempt fails deterministically, including in healthy scenarios. This makes retry behavior reproducible and exposes adapters that misreport backend failures.

| Fault | Observable failure | Available repair |
| --- | --- | --- |
| `identity_mapping` | Resolved ID disagrees with the directory; another employee receives access | `use_directory_identity` |
| `role_mapping` | Granted role differs from the requested role | `preserve_requested_role` |
| `adapter_success` | Backend failure becomes adapter success; retry is skipped | `propagate_backend_result` |
| `premature_close` | Ticket completes without a grant or permission read | `verify_before_closing` |

Faults are injected one at a time. Seeds vary employee IDs, ticket IDs, and workspace; they do not create new fault mechanisms. `healthy` is also available for a control run. These are synthetic access rules, not an implementation of an industry identity standard.

## Investigation interface

```python
from experiments_RL.Case_ServiceDesk.Agent_System.environment import InvestigationEnv

env = InvestigationEnv(budget=24)
initial = env.reset(seed=7)  # Evaluator selects a fault; policy receives no label.
observation, reward, done, info = env.step({"tool": "inspect", "artifact": "trace"})
```

The local API resembles an RL loop. An optional [OpenEnv wrapper](openenv_service_desk/README.md) now exposes the same actions over a local WebSocket server, with scripted parity checks and LLM support. Install its separate requirements to use it; the local demos keep their existing setup. A Gymnasium adapter is not implemented.

| Action | Arguments | Cost | Result |
| --- | --- | ---: | --- |
| `inspect` | `artifact`: `code`, `config`, `directory`, `trace`, or `state` | 1 | Source code or current evidence |
| `reproduce` | None | 2 | Fresh execution using current configuration |
| `repair` | `name`: one of the four repairs above | 2 | Configuration change; invalidates earlier verification |
| `verify` | None | 3 | Fresh incident replay and policy regression checks |
| `finish` | `diagnosis`, `evidence`: list of existing evidence IDs | 0 | Terminal evaluation |

Reset restores the injected configuration and clean runtime state, clears evidence and trajectories, and reproduces the initial failure. Reproduce starts with empty permissions and a new ticket while retaining configuration repairs. Verification executes independent fresh cases without modifying the observed incident state. The baseline inspects traces and directory records, applies one repair, reproduces, verifies, and submits its diagnosis: cost 9 for a faulty episode.

An unaffordable action terminates the episode. At exactly zero budget the investigator can still submit a zero-cost `finish`. Invalid actions raise `ValueError` without spending budget.

## Verification and initial reward

The evaluator checks authoritative employee identity, the requested role and workspace, unexpected grants, eligibility, approval, and correct ticket status. It does not trust the agent's identity mapping or success message. The suite covers the incident plus all combinations of three employees, two approval states, and two roles: 13 cases total.

- Each executed action earns `-0.05 × cost`.
- A correct terminal diagnosis with existing evidence references earns `+1`.
- A repair that passes the suite, with an explicit verification after the latest repair, earns `+3` at submission.
- Overall success requires both the correct diagnosis with evidence references and verified recovery.

Diagnosis and repair rewards are separate. Evidence references are checked for existence, not semantic support; grading the quality of explanations remains future work. Inspection costs are illustrative units, not measured latency or token costs. Alternative reward designs have not been compared yet.

## Boundaries and next steps

- Repairs are predefined configuration changes, not arbitrary source patches. Verification demonstrates recovery on clean replay, not cleanup of incorrect permissions already granted in a live deployment.
- The baseline has rules for the known fault families. Passing them establishes environment behavior, not learned generalization.
- Fault labels and evaluators are excluded from policy observations. Local Python internals are not a security boundary; future external agents need isolated tool access.
- Regression checks are independent of repairable configuration, but the synthetic suite is small and visible. Passing it does not establish production reliability or eliminate reward hacking.
- Next: use the OpenEnv wrapper to collect varied investigations, evaluate LLM weaknesses, and compare reward designs and learning algorithms. Add MCP, unseen mechanisms, causal experiments, and specialist agents in later stages.

## Files

- `application.py`: scenarios, target agent, tool traces, and independent verification.
- `environment.py`: investigation actions, reset, budget, reward, and trajectory recording.
- `investigator.py`: evidence-based scripted policy.
- `demo.py`: CLI and JSON trajectory export.
- `llm_investigator.py`: literal dotenv loader, DeepInfra client, and bounded LLM tool loop.
- `llm_demo.py`: live LLM evaluation and scripted comparison.
- `test_system.py`: behavioral and episode-control checks.
- `test_llm.py`: offline model-loop, transport, and configuration checks.
- `openenv_service_desk/`: optional typed OpenEnv environment, client, local server, demos, and parity/isolation tests.
- `requirements-openenv.txt`: pinned optional OpenEnv dependency.
