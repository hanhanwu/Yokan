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

Diagnosis and repair rewards are separate. Evidence references are checked for existence, not semantic support; grading the quality of explanations remains future work. Inspection costs are illustrative units, not measured latency or token costs. The environment retains this initial reward; the alternatives below are offline scores only.

## Batch evaluation and reward experiments

The November 29, 2026 batch used `deepseek-ai/DeepSeek-V4.1-Flash-1017` through the actual local OpenEnv client. All four faults plus healthy controls ran at seeds 0, 7, and 19, with budget 24 and maximum 14 calls. The model, prompt, action costs, and environment reward stayed fixed.

| Scenario | Successful episodes | Mean action cost | Mean model calls | Invalid replies |
| --- | ---: | ---: | ---: | ---: |
| Identity mapping | 3/3 | 15.00 | 11.00 | 3 |
| Role mapping | 3/3 | 8.67 | 7.33 | 3 |
| Adapter success | 3/3 | 10.00 | 7.67 | 2 |
| Premature closure | 3/3 | 10.00 | 8.00 | 3 |
| Healthy | 3/3 | 8.00 | 6.33 | 1 |

- Overall: 15/15 correct diagnoses and verified outcomes; average action cost 10.33; 121 attempted/completed model calls; 12 invalid replies; zero provider errors. No healthy case received a repair.
- Usage: 265,787 prompt tokens, 5,927 completion tokens, 271,714 total. The sum of provider-reported `estimated_cost` was 0.00729929088; this is provider metadata, not an independently checked bill or an investigation-cost unit.
- Identity cases inspected trace, code, configuration, and state, reproduced and verified the still-faulty application, then inspected the directory and repaired it. This repeated pattern is a concrete efficiency target. Pre-repair verification can be useful; these examples show an opportunity to gather decisive directory evidence earlier.
- Every invalid reply was a final submission: eight omitted `evidence_summary`; four had malformed JSON. Each recovered on its next call. Protocol repair is also an engineering improvement to consider before attributing gains to RL.
- Three seeds vary identifiers and workspace, not failure mechanisms. This is a small known-fault baseline, not a generalization result. Correct evidence references still do not establish explanation support.

### Recommended candidate reward

For a completed investigation, use this undiscounted episode return:

```text
R = (4 if successful else -1)
    - 0.05 * executed_action_cost
    - 0.02 * completed_model_calls
    - 0.05 * invalid_replies
```

- **Success:** submit the correct diagnosis with existing evidence references and explicitly verify the incident plus all 12 regression cases after the latest repair. Healthy cases can succeed without a repair. This is the current executable success definition; explanation quality is not yet graded.
- **Complete the whole task:** award the terminal +4 only when both diagnosis and verification succeed. Keep partial diagnosis/recovery metrics for analysis without giving them separate success bonuses. An incorrect diagnosis after verified repair receives the failure terminal reward.
- **Reward efficiency after correctness:** retain the original action-cost coefficient, charge a small amount for each completed model call, and add a penalty for malformed/invalid responses. Invalid replies already cost a call; the extra penalty reflects the explicit protocol objective. Token usage remains an independent metric to avoid rewarding short but incomplete evidence or coupling rewards to changing prices.
- **Make verification useful, not repeatable income:** a successful verification enables terminal success but earns no separate bonus each time. Repeating it spends cost and calls. Unnecessary healthy-case repairs and shotgun application of all repairs also spend cost; they are not separately disallowed by the current evaluator.
- **Handle limits and infrastructure differently:** budget exhaustion, a wrong submission, or reaching the call cap without submitting receives terminal -1. Provider-error episodes retain partial logs and usage but are censored from investigation rewards/outcome means; do not punish the investigator for provider availability.
- **Timing for a future trainer:** apply action penalties after execution, call/invalid penalties per completed model reply, and the outcome term at submission or policy-limit truncation. Their undiscounted sum is the formula above. The training discount and truncation adapter still need a separate decision; offline rescoring does not implement either.
- **Coefficients are proposed, not optimized:** at budget 24 and 14 calls, even a conservative success lower bound is `4 - 1.20 - 0.28 - 0.70 = 1.82`, above any failed return (at most -1). Revisit this bound if budgets or cost weights change. This preserves a substantial preference for completion over cheap abandonment.

### Offline reward checks and their limits

`rewards.py` scores four candidates on exactly the same stored episodes: current decomposed diagnosis/repair reward, success-only terminal reward, the recommended success-gated reward with costs, and a deliberately naive dense reward that adds +1 on every passing verification.

Because the live batch had no failures, 150 separate hand-authored probes cover efficient completion, extra inspection, all repairs, wrong repair, wrong diagnosis after recovery, diagnosis only, unverified repair, submission without evidence, repeated verification, and budget exhaustion. These contain 87 failures. Their authors use fault labels; they are evaluator incentive probes, not LLM behavior or an unbiased policy baseline. In healthy scenarios the probe named `wrong_repair` is a needless but harmless configuration change and still succeeds after verification.

Each efficient probe is compared with nine alternatives on its own seed/scenario: 135 specified preferences in total.

| Candidate | Preferred higher | Ties | Reversed |
| --- | ---: | ---: | ---: |
| Current reward | 135 | 0 | 0 |
| Success only | 87 | 48 | 0 |
| Recommended gated reward with costs | 135 | 0 | 0 |
| Naive dense verification bonuses | 120 | 0 | 15 |

- The current reward already orders these pairs correctly. It gives positive returns to 57 partial failures because it intentionally gives partial credit; a positive score alone does not prove a reward is wrong. The recommendation changes that objective to complete success and explicitly includes model overhead.
- Sparse success-only feedback treats efficient and wasteful successes equally. Naive dense feedback actively prefers five verifications over one in all 15 matched cases. Potential-based or one-time progress shaping would need its own design; this result rejects this naive bonus, not all dense rewards.
- Example, identity fault, hand-authored probes without model calls: efficient completion costs 7 and scores 3.65 under the recommendation; all repairs cost 13 and score 3.35; five verifications cost 19 and score 3.05; verified recovery with a wrong diagnosis costs 7 and scores -1.35 (current reward: +2.65).
- Across both live and controlled records, changing only the action-cost weight to 0.02, 0.05, or 0.10 keeps every success above every failure. This is a limited sensitivity check, not coefficient tuning.
- These checks validate intended rankings on selected trajectories. They do not prove that a trained policy will improve, prevent unsupported explanations, or establish that the candidate is superior to the current reward in training. No training has run.

### Reproduce and inspect

With the OpenEnv environment active, from the repository root (live command incurs API usage):

```bash
python -m experiments_RL.Case_ServiceDesk.Agent_System.batch --policy llm --output experiments_RL/Case_ServiceDesk/Agent_System/runs/new_llm_batch.json
python -m experiments_RL.Case_ServiceDesk.Agent_System.batch --policy controls --output experiments_RL/Case_ServiceDesk/Agent_System/runs/new_reward_controls.json
python -m experiments_RL.Case_ServiceDesk.Agent_System.reward_analysis --live experiments_RL/Case_ServiceDesk/Agent_System/runs/new_llm_batch.json --controls experiments_RL/Case_ServiceDesk/Agent_System/runs/new_reward_controls.json --output experiments_RL/Case_ServiceDesk/Agent_System/runs/new_reward_analysis.json
```

- The runner checkpoints JSON and a readable Markdown comparison after every episode. It refuses overwrites; `--resume` skips completed episodes (including provider failures) only when configuration/model/source hashes match. Changes to source require a new output path.
- `--transport direct` avoids optional OpenEnv dependencies. `--policy scripted` or `both` is available for reference; LLM remains the main development track. Controls always run directly and require budget at least 19.
- Evaluator-only replay checks complete trajectory parity and final permissions/regressions even for unfinished episodes. Selected labels, replay checks, reward candidates, and evaluator summaries are never inserted into model messages.
- Saved live records: [`runs/batch_llm_20261129.json`](runs/batch_llm_20261129.json), [readable comparison](runs/batch_llm_20261129.md). Controlled probes: [`runs/reward_controls_20261129.json`](runs/reward_controls_20261129.json). Rankings/sensitivity: [`runs/reward_analysis_20261129.json`](runs/reward_analysis_20261129.json). Generated files remain git-ignored.
- Validation: 36 tests cover the original environment/LLM/OpenEnv behavior, call/error accounting, partial outcomes, replay integrity, and reward incentives. No new training dependency is installed.

## Boundaries and next steps

- Repairs are predefined configuration changes, not arbitrary source patches. Verification demonstrates recovery on clean replay, not cleanup of incorrect permissions already granted in a live deployment.
- The baseline has rules for the known fault families. Passing them establishes environment behavior, not learned generalization.
- Fault labels and evaluators are excluded from policy observations. Local Python internals are not a security boundary; future external agents need isolated tool access.
- Regression checks are independent of repairable configuration, but the synthetic suite is small and visible. Passing it does not establish production reliability or eliminate reward hacking.
- Next: discuss the proposed reward and whether to address protocol/observation issues first, expand scenario difficulty, or pilot a trainable decision component. Add MCP, unseen mechanisms, causal experiments, and specialist agents in later stages.

## Files

- `application.py`: scenarios, target agent, tool traces, and independent verification.
- `environment.py`: investigation actions, reset, budget, reward, and trajectory recording.
- `investigator.py`: evidence-based scripted policy.
- `demo.py`: CLI and JSON trajectory export.
- `llm_investigator.py`: literal dotenv loader, DeepInfra client, and bounded LLM tool loop.
- `llm_demo.py`: live LLM evaluation and scripted comparison.
- `test_system.py`: behavioral and episode-control checks.
- `test_llm.py`: offline model-loop, transport, and configuration checks.
- `batch.py`: multi-seed collection, checkpoints, independent replay, summaries, and controlled incentive probes.
- `rewards.py`, `reward_analysis.py`: offline candidate returns, matched ranking checks, and cost sensitivity.
- `test_batch.py`: independent metrics, failure handling, and reward incentive tests.
- `openenv_service_desk/`: optional typed OpenEnv environment, client, local server, demos, and parity/isolation tests.
- `requirements-openenv.txt`: pinned optional OpenEnv dependency.
