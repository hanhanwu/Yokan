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

- Each model response selects one action through a strict provider JSON schema and provides a nonempty evidence summary, including on final submission. Local validation rejects missing, extra, or malformed fields before execution. Native function-calling support is not required. The configured model passed a live schema smoke test; other models must support this mode (there is no silent fallback).
- Identity guidance asks the investigator to compare resolved IDs with the authoritative directory before concluding identity is correct. It does not hardcode diagnosis, repair selection, or tool order.
- Only public initial observations and tool responses enter the conversation. Fault labels, evaluator summaries, credentials, and private evaluator code are excluded. Synthetic target-agent code is available through `inspect code`.
- The model can choose among the same predefined repairs as the scripted baseline. It cannot execute generated code, access the filesystem, or modify verification logic through these tools.
- Default limits: 24 investigation-cost units, 14 model calls, 2,048 output tokens per call, and a 45-second request timeout. Invalid responses receive corrective feedback and consume a model call. There is no scripted fallback or automatic provider retry.
- Console output shows actions and evidence summaries. JSON results include per-call usage, latency, validation errors, environment trajectories, outcomes, and scripted comparison. Results are checkpointed after each episode under git-ignored `runs/llm_seed<seed>.json`; use `--output` to preserve separate runs.
- API failures stop the run with a sanitized error. Model-call exhaustion is recorded as truncation, not a successful submission. Exit code 1 means at least one episode failed or the provider stopped the run.
- API usage incurs DeepInfra charges. Investigation-cost units and provider token/cost usage are separate measures. The model is fixed; these calls do not update its weights.

The transport follows [DeepInfra's documented chat-completions endpoint](https://github.com/deepinfra/docs/blob/main/quickstart.mdx). TLS verification remains enabled, with a system CA bundle fallback for macOS Python installations missing their default certificate file.

The strict `response_format` request follows [DeepInfra's structured-output documentation](https://docs.deepinfra.com/chat/structured-outputs). Evidence-ID existence, investigation budget, and independent outcome checks remain local; a response conforming to the schema can still be factually wrong.

## Application workflow

1. Resolve the employee through the directory.
2. Check eligibility and approval.
3. Grant the requested workspace role, retrying once after a transient backend failure.
4. Read permissions to verify the grant.
5. Complete the ticket only after verification; deny unapproved or ineligible requests.

Application state is in memory. In the standard scenario, each grant's first attempt fails deterministically, including in healthy scenarios. This makes retry behavior reproducible and exposes adapters that misreport backend failures. The controller experiment also defines an explicit timing variant with two transient failures and three allowed attempts.

| Fault | Observable failure | Available repair |
| --- | --- | --- |
| `identity_mapping` | Resolved ID disagrees with the directory; another employee receives access | `use_directory_identity` |
| `role_mapping` | Granted role differs from the requested role | `preserve_requested_role` |
| `adapter_success` | Backend failure becomes adapter success; retry is skipped | `propagate_backend_result` |
| `premature_close` | Ticket completes without a grant or permission read | `verify_before_closing` |

Faults are injected one at a time. Seeds vary employee IDs, ticket IDs, and workspace; they do not create new fault mechanisms. Separate scenario variants change requesters, roles, directory shape, or retry timing for the prepared controller experiment below. `healthy` is also available for a control run. These are synthetic access rules, not an implementation of an industry identity standard.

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

The evaluator checks authoritative employee identity, the requested role and workspace, unexpected grants, eligibility, approval, and correct ticket status. It does not trust the agent's identity mapping or success message. The standard suite covers the incident plus all combinations of three employees, two approval states, and two roles: 13 cases total. Expanded-directory variants have five employees and 21 cases; success still requires every generated case to pass.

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

### Improved baseline and current reward recommendation

The follow-up preserved the original batch and reran the same 15 scenarios with the same model, OpenEnv transport, budget, costs, and independent evaluator. Two engineering changes were applied together: strict provider JSON Schema with local validation and an explicit complete final-reply example; and guidance to check authoritative directory evidence before concluding identity is correct. No model weights or environment rewards changed.

| Measure | Original | Improved |
| --- | ---: | ---: |
| Correct diagnosis plus verified outcome | 15/15 | 15/15 |
| Mean action cost | 10.33 | 8.80 |
| Completed model calls | 121 | 100 |
| Invalid replies | 12 | 0 |
| Total tokens | 271,714 | 170,990 |
| Identity directory inspected before first verification | 0/3 | 3/3 |

- Identity cost fell from 15 to 8 for every seed; calls fell from 11 to 6. Overall action cost decreased 14.8% and calls 17.4%. There were zero provider errors and no healthy-case repairs.
- Tradeoff: directory inspection also appeared in other scenarios. Mean costs were identity 8, role 8, adapter 8.67, premature closure 10.33, healthy 9. The last two increased from 10 and 8 respectively; this is not an improvement on every scenario. The policy still chooses its actions rather than executing a prescribed sequence.
- Both changes were evaluated together, so their individual effects are not isolated. Hosted generations can vary. These are engineering gains on known mechanisms, not RL results or generalization evidence.
- Improved batch usage: 164,781 prompt + 6,209 completion = 170,990 tokens; provider-reported estimated-cost sum 0.00572113024. One extra live first-action schema smoke call was made before the batch; its usage is saved separately and excluded from batch totals.

The current recommendation is `gated_cost_v2`, an offline candidate:

```text
R = (4 if successful else -1)
    - 0.05 * executed_action_cost
    - 0.02 * completed_model_calls
```

- **Only change from v1:** remove the extra `-0.05 * invalid_replies`. The configured strict-schema interface produced zero invalid replies in this batch; use the interface to constrain formatting and focus the reward on completing an efficient investigation. Invalid replies remain logged, consume a model call, and can exhaust the call limit. Zero observed errors is not a guarantee; reconsider explicit penalties if semantic/action validation errors become a meaningful behavior to optimize.
- **Keep success and costs:** the same complete-success gate, failure term, action-cost weight, and call-cost weight remain. No directory-specific bonus or prescribed action sequence is rewarded. Extra inspections, shotgun repairs, and repeated verification incur ordinary costs. Evidence support remains an evaluation limitation.
- **No duplicate protocol penalty is needed for this starting objective:** after removal, 14 invalid replies and no executed actions would score `-1 - 0.02*14 = -1.28`; they cannot produce success. Provider failures remain censored rather than assigned policy-failure rewards.
- **Correctness remains dominant:** at budget 24 and 14 calls, even a conservative successful return is at least `4 - 0.05*24 - 0.02*14 = 2.52`, while any failed return is at most -1. These coefficients remain proposals rather than tuned values.
- **Offline validation:** v2 passes the same 135/135 matched controlled-trajectory preferences. V1 and v2 give identical scores on the improved batch because it has no invalid replies. Applying v2 consistently to both live batches gives mean returns 3.322 before and 3.427 after; this reflects the measured cost/call reduction rather than a scoring-rule change between batches. The original v1 analysis is preserved.
- **Timing:** charge action/call costs per executed action/completed reply and assign +4 or -1 at submission or policy budget/call-limit truncation. The formula is their undiscounted sum. The later controller pilot implements this with gamma 1 and explicit limit handling; the live environment retains its original illustrative reward.
- Artifacts: [improved live report](runs/batch_llm_improved_20261129.md), [full trajectories](runs/batch_llm_improved_20261129.json), [matched comparison and reward checks](runs/reward_analysis_improved_20261129.json), [single schema smoke completion](runs/schema_smoke_improved_20261129.json). Generated files remain git-ignored.

### Initial candidate reward (v1, historical)

The initial recommendation used this undiscounted episode return. See the improved-baseline follow-up below for the current recommendation.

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

The original analysis scored four candidates on exactly the same stored episodes: current decomposed diagnosis/repair reward, success-only terminal reward, the initial success-gated reward with costs, and a deliberately naive dense reward that adds +1 on every passing verification. The follow-up adds `gated_cost_v2` while preserving the original candidate for comparison.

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
- These checks validate intended rankings on selected trajectories. They do not prove that a trained policy will improve, prevent unsupported explanations, or establish that the candidate is superior to the current reward in training. No training had run at the time of this original reward analysis; the subsequent pilot is reported below.

### Reproduce and inspect

With the OpenEnv environment active, from the repository root (live command incurs API usage):

```bash
python -m experiments_RL.Case_ServiceDesk.Agent_System.batch --policy llm --output experiments_RL/Case_ServiceDesk/Agent_System/runs/new_llm_batch.json
python -m experiments_RL.Case_ServiceDesk.Agent_System.batch --policy controls --output experiments_RL/Case_ServiceDesk/Agent_System/runs/new_reward_controls.json
python -m experiments_RL.Case_ServiceDesk.Agent_System.reward_analysis --live experiments_RL/Case_ServiceDesk/Agent_System/runs/new_llm_batch.json --controls experiments_RL/Case_ServiceDesk/Agent_System/runs/new_reward_controls.json --output experiments_RL/Case_ServiceDesk/Agent_System/runs/new_reward_analysis.json
```

- Add `--baseline experiments_RL/Case_ServiceDesk/Agent_System/runs/batch_llm_20261129.json` to the analysis command for a matched before/after comparison. It requires matching model, seeds, policy, transport, budget, call cap, and scenario keys; both batches are rescored with the same candidate definitions.
- The runner checkpoints JSON and a readable Markdown comparison after every episode. It refuses overwrites; `--resume` skips completed episodes (including provider failures) only when configuration/model/source hashes match. Changes to source require a new output path.
- `--transport direct` avoids optional OpenEnv dependencies. `--policy scripted` or `both` is available for reference; LLM remains the main development track. Controls always run directly and require budget at least 19.
- Evaluator-only replay checks complete trajectory parity and final permissions/regressions even for unfinished episodes. Selected labels, replay checks, reward candidates, and evaluator summaries are never inserted into model messages.
- Saved live records: [`runs/batch_llm_20261129.json`](runs/batch_llm_20261129.json), [readable comparison](runs/batch_llm_20261129.md). Controlled probes: [`runs/reward_controls_20261129.json`](runs/reward_controls_20261129.json). Rankings/sensitivity: [`runs/reward_analysis_20261129.json`](runs/reward_analysis_20261129.json). Generated files remain git-ignored.
- Validation: the 40 baseline/reward tests remain, with 17 additional controller/scenario/OpenEnv preparation tests described below. No new training dependency is installed.

## Controller preparation — review before training

This section records the original **preparation-only** stage. The subsequent evidence-aware pilot below supersedes its controller input representation. The controller, episode-level learning/evaluation harness, scenario split, reward connection, and checkpoint/comparison guards were implemented without live API calls, a training campaign, or a trained checkpoint. Unit tests used fake completions and disposable artificial learner updates.

- **First learner:** tabular [Q-learning (Watkins and Dayan)](https://www.gatsby.ucl.ac.uk/~dayan/papers/cjch.pdf), with learning rate 0.2 and undiscounted `gamma=1`. This avoids adding a neural-network/GPU stack for a small set of choices. DQN/PPO and LLM-weight training remain alternatives for later. The coarse controller observation is not guaranteed Markov; there is no convergence or optimality claim.
- **Controller inputs:** public budget bucket, mask of inspected artifacts, current verification status, whether a repair occurred, last tool, call/decision buckets, ticket status, requested role, and approval state. The controller gets no fault label, variant name, seed, employee ID, evaluator internals, or handcrafted diagnosis detector. It does not interpret raw evidence text; the fixed LLM does.
- **Eight choices:** ask the LLM for its next action; directly inspect code, configuration, directory, trace, or state; reproduce; verify. Direct actions return real environment evidence to the LLM conversation. The LLM alone chooses specific repairs and submits diagnosis/evidence. The controller therefore learns workflow choices, not the entire root-cause reasoning process.
- **Validity masks:** direct actions must fit the remaining action budget; asking the LLM must fit the call cap. Repeated inspections and verification remain possible and incur cost; no prescribed investigation sequence is built into the learner. An untrained controller breaks ties by asking the LLM, giving exactly the fixed-LLM conversation and trajectory on identical fake completions. Frozen inference never updates Q values.
- **Reward v2 stays unchanged:** `(4 if success else -1) - 0.05*action_cost - 0.02*completed_model_calls`. The controller ignores the environment's older illustrative reward for learning. Actual costs and completed replies are charged at each controller decision; success/failure is assigned once at submission or policy-limit truncation. Their sum is checked against independent episode rescoring. Provider-interrupted episodes are censored in full and cannot update Q values.
- **Bounds:** common action budget 24 and model-call cap 14; controller decision cap 48. The extra decision cap bounds direct tool choices and does not add a new shaping penalty. Repair invalidates prior verification. Checkpoints preserve Q values, update counts, schema, and exploration RNG state; no model weights are saved or updated.

The frozen scenario split is:

| Split | Variants | Seeds | Scenarios |
| --- | --- | --- | ---: |
| Train | Standard; another eligible requester; viewer-role request | 11, 23, 37, 53 | 60 |
| Validation | Renamed/reordered directory with five records | 101, 103 | 10 |
| Test | Combined renamed-directory + different requester + viewer role; two-failure retry timing | 211, 223 | 20 |

- Every seed/variant includes the four faults and healthy control. Fault injection targets the actual requester/role so all four mechanisms remain visible in each variant. Expanded directories add regression cases, not a weaker evaluator.
- Variant sets and seeds are disjoint. Validation selects a checkpoint by success count, then lower action cost, then fewer calls. Selection requires the complete validation split from one frozen checkpoint; test rows and provider-interrupted validation cannot select weights. The test manifest is fixed now and must not be used to tune training decisions later.
- These are held-out input/behavior variants of known faults, not new fault mechanisms. Further generalization claims require a separate unseen-mechanism benchmark.

After review, the intended workflow is: choose a live-call/episode budget; run a small real-model smoke check of direct-evidence handoff; train on the train split with exploration; select on validation; freeze the chosen checkpoint; evaluate the entire test split. The live scheduling/budget decision and orchestration of a longer run remain next-stage work, not an already executed experiment. Repeat with multiple learner seeds before stronger claims.

The final comparison will include:

| Policy | Purpose |
| --- | --- |
| Improved fixed LLM | Fresh reference on the same new test scenarios, model, code, and budgets |
| Untrained controller + fixed LLM | Check whether differences come from learning rather than the wrapper |
| Trained controller + fixed LLM | Measure the effect of learned workflow choices |

- Report correct diagnoses, verified outcomes, complete success, action cost, model calls, invalid replies, tokens, reward, and provider failures. Also report cost on scenarios where **all three** succeed, so cheap failures cannot masquerade as efficient successful investigation. Provider-interrupted scenarios are censored across the matched comparison, with counts and partial token usage retained.
- Comparison requires the full test split, identical model/budgets/transport, zero exploration, no learning, and one frozen checkpoint per controller policy. It rejects an untrained checkpoint labeled as trained or a checkpoint swap between scenarios. Historical 15-episode reports are preserved but are not substitutes for this fresh comparison.
- **Checks completed:** 57 automated tests, including all six variants/five faults over three seeds, independent repair regressions, protocol parity, reward sums, limits, provider censoring, split/checkpoint guards, save/load, and OpenEnv direct-tool/LLM handoff with fake completions. These establish plumbing, not trained performance.

Prepare review artifacts without loading credentials, calling a model, or training:

```bash
python3 -m experiments_RL.Case_ServiceDesk.Agent_System.controller_experiment --output experiments_RL/Case_ServiceDesk/Agent_System/runs/controller_preparation_20261129
```

The new directory contains a [manifest](runs/controller_preparation_20261129/manifest.json) with split definitions/source hashes and an [untrained checkpoint](runs/controller_preparation_20261129/untrained_controller.json) with an empty Q table and zero training episodes/updates. The command refuses an existing output directory. These generated artifacts are git-ignored.

## Evidence-aware controller pilot

The user subsequently authorized **adding evidence summaries first, then training the evidence-aware controller**. The pilot under `runs/evidence_controller_pilot_20261129_v2/` is **complete**. It did not improve on the fixed LLM. Preparation tests and exploratory training outcomes are separate from the frozen test comparison below.

- **Evidence input:** after each nonterminal tool action, the same fixed hosted LLM summarizes only the public initial observation and observed tool history into up to four facts and three unresolved questions. Facts cite existing evidence IDs. The summarizer does not receive the selected fault, variant, split, seed, evaluator metadata, or private fields; its role is to describe observations, not prescribe tool choices or repairs. The investigator still sees the original tool evidence.
- **Trainable policy:** generic signed hashing of summary words/bigrams plus public progress features feeds a small linear Q function (1,024 features × eight action choices). The controller can therefore respond to evidence contents rather than progress alone. Generic identifier normalization limits memorizing employee/ticket IDs; there is no handwritten fault detector or root-cause feature list. This is lexical feature learning, not a pretrained semantic embedding or LLM-weight update. Hashed features can collide and synonyms need not share representations.
- **Reason for changing the learner representation:** an exact table keyed by unrestricted text would rarely revisit the same state. Linear features share parameters across summaries. The original tabular progress-only controller remains intact. Linear off-policy Q-learning on partially observed histories has no convergence/optimality guarantee; this small pilot may fail to improve.
- **Summary overhead is charged:** summary and investigator calls share the same 14-call episode cap; both kinds incur `-0.02` per completed call and contribute tokens/latency/provider errors. Reward v2 otherwise stays unchanged. The fixed-LLM reference has no extra summarizer. The untrained and trained evidence-aware policies both pay for it, separating architectural overhead from learning effects. Invalid summary shape/reference/length terminates the episode as an investigation failure; provider interruption censors the whole episode and blocks updates.
- **Frozen schedule:** learner seed 0, alpha 0.05, gamma 1; up to 30 balanced training scenarios (all three train variants × five fault/control labels at seeds 11 and 23), exploration 0.6 → 0.2. This is a subset of the frozen 60-scenario train pool. Training cap 350 provider attempts; candidate checkpoints at episode 15 and at the end; the same ten validation scenarios select by success first, cost second, calls third. All 20 frozen test scenarios then run for the fixed LLM, untrained evidence-aware controller, and chosen trained controller, with no updates/exploration.
- **Total call bound:** 1,500 attempts announced for this work. An initial smoke run made two calls before stopping on a question-length bound; its artifacts remain in `runs/evidence_controller_pilot_20261129/`. Fact/question bounds were relaxed to 500/300 characters and stated explicitly in the prompt. The corrected run allows at most 1,498 additional attempts. No failed smoke data trains the policy. Provider-call logs checkpoint after every request; reports, episode trajectories, and learned checkpoints checkpoint throughout the run.
- **Limits of summarization:** schema and evidence-reference checks do not prove that facts faithfully describe their cited evidence. A summary can omit distinctions, hallucinate, or lose temporal context. Known fault families and one learner seed also limit claims. Test results are not used to tune this run, and the same test split must not become a development set afterward.
- **Checks before live training:** 68 tests passed, adding content-sensitive/ID-normalized features, summary billing and caps, malformed summaries, provider censoring, linear updates/checkpoints, budget ledger, balanced train schedule, and summary-aware OpenEnv handoff using fake replies. The corrected real-model smoke completed a healthy investigation successfully before learning began.

### Pilot results — November 29, 2026

- Training stopped at its 350-attempt cap after 28 of the 30 scheduled episodes. All 15 train variant/fault combinations were covered. One episode had a provider timeout and was excluded from updates: 27 learned episodes produced 231 TD updates. No LLM weights changed.
- Validation selected `checkpoint_final.json`: 8/10 complete investigations versus 7/10 for the episode-15 checkpoint. Both checkpoints chose `ask_llm` on all 66 observed validation decisions; different validation scores therefore do not establish a learned behavioral improvement.
- All three policies attempted the same 20 held-out scenarios. A provider outage affected all three attempts for `retry_depth/223/premature_close`; that scenario is censored across the matched comparison, leaving 19. There was also one provider timeout during training. Errors and partial usage remain in the logs.

| Matched test metric | Fixed LLM | Untrained evidence-aware controller | Trained evidence-aware controller |
| --- | ---: | ---: | ---: |
| Complete diagnosis + verified outcome | 19/19 | 16/19 | 16/19 |
| Explicitly verified outcomes | 19/19 | 19/19 | 19/19 |
| Mean action cost | 8.84 | 8.89 | 8.95 |
| Mean completed calls, summaries included | 6.79 | 12.42 | 12.42 |
| Mean reward v2 | 3.422 | 2.517 | 2.515 |
| Provider-error episodes, all 20 attempts | 1 | 1 | 1 |
| Tokens, all 20 attempts including partial usage | 240,229 | 432,848 | 447,982 |

- **What failed:** each controller had three call-limit failures after successful explicit verification, before final diagnosis submission. There were no wrong submitted diagnoses or invalid replies in the test run. The stricter end-to-end success definition requires that final submission; repair verification alone is reported separately.
- **What the trained policy actually chose:** all 132 test controller decisions were `ask_llm`; zero were direct evidence gathering, reproduction, or verification. Training changed action values but did not produce a different greedy workflow on observed validation/test states. Differences between the two controller columns are not evidence of learning gains; their observed controller choices were identical and hosted LLM generations can vary.
- **Successful-case cost check:** 15 scenarios succeeded under all three policies. Mean action costs on that common subset were 8.60 / 8.53 / 8.53. This tiny subset difference is not an overall improvement, given the missing submissions, extra calls/tokens, and unchanged controller choices.
- **Resources and audit:** 1,227 attempts in the corrected run plus two aborted-smoke attempts = 1,229 total, below the announced 1,500 cap. Known provider-reported usage across both runs: 2,367,404 tokens; estimated-cost-field sum 0.10883861968 (not an independently verified bill; failed-request charges may be unknown). Audit reconciles all attempts/completions with episode records, confirms frozen selected weights, rechecks comparison metrics, and verifies 27 source snapshot hashes. All 68 automated tests passed on the final functional code.
- **Interpretation:** the full RL train/validate/frozen-test workflow now runs, but this small one-seed pilot does not show improved decision-making or generalization. Mandatory per-tool summaries add measurable overhead. A reasonable next engineering experiment is selective/on-demand summaries, followed by a better-supported learning experiment using training/validation data. Do not increase training or alter the reward merely to make this test result look better; reserve a fresh confirmatory test set if these results guide changes. Reward v2 remains unchanged.

```bash
# Live model usage; choose a new output directory:
python -m experiments_RL.Case_ServiceDesk.Agent_System.controller_pilot --output experiments_RL/Case_ServiceDesk/Agent_System/runs/new_evidence_controller_pilot --max-live-calls 1500 --train-episodes 30 --seed 0
```

The [pilot manifest](runs/evidence_controller_pilot_20261129_v2/manifest.json) freezes source hashes, prompts, encoder, split/schedule, and bounds. Its inherited zero counters describe manifest creation; final totals are in the [report](runs/evidence_controller_pilot_20261129_v2/report.json) and [per-request ledger](runs/evidence_controller_pilot_20261129_v2/provider_calls.jsonl). Also available: [readable comparison](runs/evidence_controller_pilot_20261129_v2/report.md), [selected trained checkpoint](runs/evidence_controller_pilot_20261129_v2/selected.json), [per-case CSV](runs/evidence_controller_pilot_20261129_v2/test_metrics.csv), [audit](runs/evidence_controller_pilot_20261129_v2/audit.json), and [exact runtime Python snapshot](runs/evidence_controller_pilot_20261129_v2/source_snapshot). Generated artifacts remain git-ignored.

## Boundaries and next steps

- Repairs are predefined configuration changes, not arbitrary source patches. Verification demonstrates recovery on clean replay, not cleanup of incorrect permissions already granted in a live deployment.
- The baseline has rules for the known fault families. Passing them establishes environment behavior, not learned generalization.
- Fault labels and evaluators are excluded from policy observations. Local Python internals are not a security boundary; future external agents need isolated tool access.
- Regression checks are independent of repairable configuration, but the synthetic suite is small and visible. Passing it does not establish production reliability or eliminate reward hacking.
- Next: discuss the negative pilot result and summary overhead before authorizing another experiment. Keep the fixed LLM as the current stronger reference. Add MCP, unseen mechanisms, causal experiments, and specialist agents in later stages.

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
- `controller.py`: public progress encoding, tabular policy/checkpoints, fixed-LLM handoff, and reward-v2 transitions.
- `controller_experiment.py`: preparation-only CLI, frozen split, future episode harness, validation ranking, and test comparison guards.
- `test_controller.py`: offline controller, split, reward, checkpoint, and comparison checks.
- `evidence_controller.py`: frozen-LLM evidence summaries, generic text features, linear Q policy, and paid summary-aware loop.
- `controller_pilot.py`: bounded live orchestration, request ledger, training/checkpoints, validation selection, and frozen test report.
- `test_evidence_controller.py`: summary grounding references, content-aware features, overhead/caps, learner, and request-budget checks.
- `openenv_service_desk/`: optional typed OpenEnv environment, client, local server, demos, and parity/isolation tests.
- `requirements-openenv.txt`: pinned optional OpenEnv dependency.
