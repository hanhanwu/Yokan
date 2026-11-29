# Service-desk reliability environment

A local, standard-library-only experiment with two roles:

- **Target application:** a deterministic enterprise agent processes access requests using directory, policy, approval, permission, and ticket tools.
- **Investigator:** a scripted policy reads evidence, diagnoses a failure, applies a configuration repair, and verifies the repaired workflow.

This implements the environment and baseline, not RL training or an LLM agent. No real accounts, external services, or model credentials are needed. Python 3.10+ is required.

## Run

From the repository root:

```bash
python3 -m experiments_RL.Case_ServiceDesk.Agent_System.demo
python3 -m experiments_RL.Case_ServiceDesk.Agent_System.demo --fault adapter_success --seed 7 --output /tmp/service-desk-trajectory.json
python3 -m unittest experiments_RL.Case_ServiceDesk.Agent_System.test_system -v
```

The demo runs all four faults by default. JSON output includes the initial policy observation, each action and response, evidence IDs, rewards, costs, and terminal outcome. The separate `evaluation` field contains the injected label for analysis; never feed that field to a policy.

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

The API resembles an RL loop but is not yet a Gymnasium or OpenEnv adapter.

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
- Next: inspect AppWorld/OpenEnv integration choices; generate trajectories from varied policies; compare reward designs and learning algorithms. Add LLMs, MCP, unseen mechanisms, causal experiments, and specialist agents in later stages.

## Files

- `application.py`: scenarios, target agent, tool traces, and independent verification.
- `environment.py`: investigation actions, reset, budget, reward, and trajectory recording.
- `investigator.py`: evidence-based scripted policy.
- `demo.py`: CLI and JSON trajectory export.
- `test_system.py`: behavioral and episode-control checks.
