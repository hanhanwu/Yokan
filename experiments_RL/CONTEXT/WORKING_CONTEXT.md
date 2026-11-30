# RL for enterprise agent reliability

## Resume here

- **Last updated:** November 29, 2026. Read this handoff, then inspect relevant source and current git changes.
- **Goal:** learn when an investigator should gather evidence, verify, or ask a fixed LLM, while preserving correct diagnosis and verified recovery at lower cost.
- **Current result:** the first evidence-aware RL controller pilot completed training, validation, and frozen testing through OpenEnv. It did **not** outperform the fixed LLM. Keep the improved fixed LLM as the working baseline.
- **Main finding:** the trained controller chose `ask_llm` on all 132 test decisions. Mandatory evidence summaries added overhead; both controller versions had three call-limit failures before final submission, despite passing verification.
- **Next:** diagnose the controller using existing training/validation logs before changing the architecture or spending more on training. Follow the five-step plan below. Why direct actions failed to become preferred is still unverified.
- **Scope:** this update records the review and proposed next work; it does not launch another experiment. The previously authorized bounded pilot is finished. No LLM weights have been updated.
- **Working style:** learn through practical experiments with short explanations. Use simple diagrams, colors for component roles, and circled numbers for process stages. Keep documentation concise; retain the investigator table and system diagram.

## What exists

| Investigator | How it chooses actions | Status |
| --- | --- | --- |
| Scripted rules | Handwritten rules for known faults | Implemented; cheap reference |
| Fixed LLM | Interprets evidence and chooses tools, repairs, and diagnosis | Implemented; strongest current baseline |
| LLM with learned controller | Controller chooses direct tools or delegates one action to the fixed LLM | Evidence-aware pilot trained; no improvement |
| RL-trained LLM | Updates the investigator LLM's weights | Deferred |
| Specialist agents | Delegate and share evidence | Deferred |

The earlier progress-only tabular controller remains in `controller.py`. The completed evidence-aware pilot uses **linear Q-learning**, not tabular text lookup, DQN, PPO, or LLM fine-tuning. Bandits and other algorithms are possible later comparisons, not required next layers.

## How the system fits together

```mermaid
flowchart TB
    RUN["Experiment runner / learner"]
    C["RL controller"]
    L["Fixed LLM"]
    O["OpenEnv client / server"]
    subgraph ENV["RL investigation environment"]
        T["Investigation tools + budget"]
        A["Agentic environment: service-desk simulator"]
        V["Independent evaluator"]
        T --> A
        A --> V
    end
    RUN --> C
    C <-->|Ask / respond| L
    C -->|Actions| O
    O <--> T
    V -->|Evidence / results| O
    O -->|Observations| C
    V -->|Outcome / costs| RUN
    RUN -.->|Training updates| C

    classDef decision fill:#DBEAFE,stroke:#2563EB,color:#172554
    classDef connection fill:#EDE9FE,stroke:#7C3AED,color:#2E1065
    classDef environment fill:#FFEDD5,stroke:#EA580C,color:#431407
    classDef evaluation fill:#DCFCE7,stroke:#16A34A,color:#052E16
    class C,L decision
    class O connection
    class T,A environment
    class RUN,V evaluation
    style ENV fill:#FFF7ED,stroke:#EA580C,color:#431407
```

- **Target application:** deterministic service-desk agent resolves identity, checks eligibility/approval, grants a role with retries, reads permissions, and completes or denies a ticket. It is the application under investigation.
- **RL environment:** wraps that application with resettable incidents, evidence, investigation actions, budgets, and independent outcome checks.
- **OpenEnv:** transports typed actions/observations and manages independent sessions. It does not choose actions or train policies. The local wrapper uses OpenEnv 0.15.0 and preserves direct-environment behavior on tested scenarios.
- **Fixed LLM:** serves as investigator when called; a separate call to the same fixed model summarizes evidence in the evidence-aware architecture.
- **Controller and learner:** choose the next step and update only the small controller's action values from training episodes.

### How RL works here

1. Read public evidence summaries and investigation progress.
2. Choose one of eight actions: inspect code/config/directory/trace/state, reproduce, verify, or `ask_llm`.
3. Execute the action and observe its result; repeat until submission or a limit.
4. Score complete success and total cost.
5. During training only, update controller weights to favor choices associated with better returns.

`ask_llm` delegates **one action**, not the remainder of the episode. The LLM sees original evidence history and can inspect, reproduce, repair, verify, or finish. Only the LLM selects repairs and submits diagnoses in the controller architecture. Direct controller actions are added to its history.

The intended learned behavior might favor directory inspection when it leads to a correct, cheaper identity investigation. This was an objective, not an observed pilot improvement.

## Environment and reward contract

- Four injected faults: `identity_mapping`, `role_mapping`, `adapter_success`, `premature_close`; also a `healthy` control. Seeds vary identifiers/workspace; variants change requester, role, directory, or retry timing. These remain known fault mechanisms.
- `inspect` costs 1; `reproduce` 2; predefined configuration `repair` 2; `verify` 3; `finish` 0. Pilot limits: action budget 24, total completed model calls 14, controller decisions 48.
- Reset restores the injected configuration and clean runtime state. Reproduction runs fresh data under current configuration. Repairs invalidate earlier verification; verification runs fresh incident/regression cases (13 normally, 21 with expanded directories).
- Complete success requires a correct submitted diagnosis, nonempty existing evidence references, and explicit passing verification after the latest repair. Authoritative directory/request records determine expected permissions; agent success messages are insufficient.
- **Controller reward v2:** `R = (+4 if complete success else -1) - 0.05 * executed_action_cost - 0.02 * completed_model_calls`. Costs accrue per step; the outcome term occurs once at submission or policy-limit termination. Gamma is 1.
- All completed investigator and summary calls count. No bonus for repeated verification and no separate invalid-reply penalty. Invalid replies still consume calls; malformed summaries terminate the investigation as failures.
- The environment's original reward is separate: action costs plus diagnosis/recovery partial credit. Controller training uses v2; do not confuse the two returns.
- Provider-error episodes are censored in full and excluded from learning. Test scenarios interrupted for any policy are censored across the matched comparison; preserve errors and partial usage.
- Policy inputs exclude injected labels, scenario names, split, seed, and private evaluator metadata. Public identifiers may appear in evidence; the feature encoder normalizes identifiers generically.
- Evidence-reference existence is checked, but explanation support and summary faithfulness are not semantically graded. Repairs are predefined configuration changes, not arbitrary code patches or cleanup of already incorrect live grants. Local Python sessions are not a security sandbox.

## Completed work and results

### Environment, baselines, and reward checks

- Built the simulator, independent evaluator, scripted/fixed-LLM investigators, and OpenEnv wrapper with parity/session-isolation tests.
- Ran original and improved fixed-LLM batches: four faults plus healthy at seeds 0, 7, 19, using `deepseek-ai/DeepSeek-V4.1-Flash-1017` through OpenEnv.
- Both batches achieved 15/15 complete successes. Strict provider schema/local validation/final-reply example plus authoritative-directory guidance reduced mean action cost 10.33 → 8.80, calls 121 → 100, and invalid replies 12 → 0. Changes were evaluated together; effects are not isolated and some scenario costs increased.
- Compared five reward candidates using stored episodes and 150 hand-authored incentive probes. V2 satisfied 135/135 specified matched preferences. These checks support incentive design; offline rescoring does not train a policy or prove behavioral improvement.
- Details and historical artifacts: [baseline and reward report](../Case_ServiceDesk/Agent_System/README.md#improved-baseline-and-current-reward-recommendation).

### Evidence-aware controller pilot

- **Input:** fixed-LLM summary of up to four cited facts and three unresolved questions after each nonterminal tool action, when call allowance remains. Generic signed word/bigram hashing plus public progress feeds 1,024 features; no handwritten fault detector. Original evidence stays available to the investigator.
- **Learner:** linear Q-learning, alpha 0.05, gamma 1, learner seed 0, exploration 0.6 → 0.2. Summaries are lexical features, not pretrained semantic embeddings; collisions and information loss are possible.
- **Frozen pools:** train 60 (standard/alternate-requester/viewer-request; seeds 11, 23, 37, 53); validation 10 (renamed directory; 101, 103); test 20 (combined request and deeper retries; 211, 223). Each variant/seed includes four faults plus healthy.
- Scheduled 30 balanced episodes from the train pool; the 350-attempt training cap stopped execution after 28 attempts. One provider-interrupted episode was excluded, leaving 27 learned episodes and 231 TD updates. All 15 train variant/fault combinations were covered.
- Validation selected the final checkpoint (8/10 success) over episode 15 (7/10), using success, then cost, then calls. Both chose `ask_llm` on all observed validation decisions; score differences do not establish learned behavioral gains.
- All policies attempted the same 20 frozen test cases. A provider outage on one scenario left 19 matched evaluable cases.

| Matched test metric | Fixed LLM | Untrained controller | Trained controller |
| --- | ---: | ---: | ---: |
| Complete success | 19/19 | 16/19 | 16/19 |
| Explicitly verified outcome | 19/19 | 19/19 | 19/19 |
| Mean action cost | 8.84 | 8.89 | 8.95 |
| Mean completed calls, summaries included | 6.79 | 12.42 | 12.42 |
| Mean reward v2 | 3.422 | 2.517 | 2.515 |

- Each controller's three failures exhausted calls after verification but before final submission. No wrong submitted diagnoses or invalid replies occurred in test.
- **Behavior audit:** all 132 trained-controller test choices were `ask_llm`; no direct evidence gathering, reproduction, or verification. Weights changed, but the observed greedy workflow did not. Differences between controller columns are not demonstrated learning gains.
- Summary overhead is measured; the reason direct actions did not become preferred remains to be diagnosed. This one-seed, small known-mechanism pilot does not show an RL advantage or unseen-mechanism generalization.
- **Audit:** 1,229 total provider attempts including two aborted-smoke calls, below the 1,500 bound. Corrected run had four provider errors: one training and three test. Audit reconciled records, frozen weights, and 27 source snapshot hashes.
- **Last recorded checks:** 68 automated tests passed on the final functional code. This documentation cleanup does not rerun training or those tests.
- **Artifacts:** [readable report](../Case_ServiceDesk/Agent_System/runs/evidence_controller_pilot_20261129_v2/report.md), [full report](../Case_ServiceDesk/Agent_System/runs/evidence_controller_pilot_20261129_v2/report.json), [audit](../Case_ServiceDesk/Agent_System/runs/evidence_controller_pilot_20261129_v2/audit.json), [manifest](../Case_ServiceDesk/Agent_System/runs/evidence_controller_pilot_20261129_v2/manifest.json), [selected checkpoint](../Case_ServiceDesk/Agent_System/runs/evidence_controller_pilot_20261129_v2/selected.json). Per-request ledger, episodes, CSV, and runtime source snapshot are in the same directory. Initial failed-smoke artifacts remain separately preserved; they did not train the policy.

## Suggested next work — in order

The user agreed these five steps make sense. They are proposed work, not completed experiments. Start with existing logs; keep reward v2 unchanged while diagnosing this result.

1. **Explain why the controller always delegates.** Inspect train/validation action coverage, exploration, learned action values, updates/credit assignment, and whether summaries retain decision-relevant distinctions. Separate measured facts from hypotheses. Deliver a short explanation supported by actual states, choices, and values before selecting a fix.
2. **Test a cheaper evidence representation without learning first.** Compare structured public tool results/progress or selective/on-demand summaries against mandatory summaries. Measure overhead and complete success so architecture effects are separate from learning effects. Keep policy information comparable; do not introduce hidden-label features.
3. **Establish that different choices can help.** On train/development scenarios, compare the fixed LLM, a simple evidence-first policy, and controlled alternative action sequences. Check whether direct choices reliably preserve success while reducing total cost/calls. If useful alternatives are not demonstrated, more RL training is premature.
4. **Shrink the first learning decision.** Start with “gather one more piece of evidence or hand control to the LLM?” Specify the evidence action and handoff duration explicitly; this is a proposed redesign of the current eight-choice controller. Compare learned and untrained versions of the same architecture. Add evidence selection and verification timing only after a learning benefit is demonstrated.
5. **Run a fresh confirmatory comparison.** After development checks, use multiple learner seeds, validation-only selection, frozen policies, matched budgets/model/transport, and all summary/token/call overhead. Report complete success plus separate diagnosis/verification metrics and costs on common successes. Reserve a fresh test set: the current test has now informed design and is no longer untouched confirmation for subsequent changes.

Defer larger training budgets, reward retuning, LLM-weight training, DQN/PPO comparisons, causal interventions, and specialist agents until the immediate controller question is resolved. MCP, Gymnasium adapters, container deployment, and unseen fault mechanisms are also later work, not existing capabilities.

## Source map and operation

| Source | Responsibility |
| --- | --- |
| [application.py](../Case_ServiceDesk/Agent_System/application.py) | Scenarios, target application, traces, independent outcome/regression checks |
| [environment.py](../Case_ServiceDesk/Agent_System/environment.py) | Actions, reset, budgets, evidence IDs, original reward, trajectories |
| [investigator.py](../Case_ServiceDesk/Agent_System/investigator.py), [llm_investigator.py](../Case_ServiceDesk/Agent_System/llm_investigator.py) | Scripted baseline; fixed-model transport and validated action loop |
| [batch.py](../Case_ServiceDesk/Agent_System/batch.py), [rewards.py](../Case_ServiceDesk/Agent_System/rewards.py), [reward_analysis.py](../Case_ServiceDesk/Agent_System/reward_analysis.py) | Collection, replay, metrics, reward v2, offline reward comparisons |
| [controller.py](../Case_ServiceDesk/Agent_System/controller.py) | Public progress, eight choices, original tabular learner and LLM handoff |
| [evidence_controller.py](../Case_ServiceDesk/Agent_System/evidence_controller.py) | Summaries, hashed features, linear learner, summary-aware episode loop |
| [controller_experiment.py](../Case_ServiceDesk/Agent_System/controller_experiment.py) | Frozen splits, episode harness, validation/test protections; CLI prepares artifacts only |
| [controller_pilot.py](../Case_ServiceDesk/Agent_System/controller_pilot.py) | Live schedule, provider ledger, training, checkpoint selection, test report |
| [openenv_service_desk/](../Case_ServiceDesk/Agent_System/openenv_service_desk/README.md) | Typed client/server wrapper, setup, parity and session tests |

- Full commands and historical details: [Agent_System README](../Case_ServiceDesk/Agent_System/README.md). Optional integration environment: `Agent_System/.venv-openenv`; OpenEnv requirements are separate from the standard-library core.
- Root `.env` or process environment provides `deepinfra_api_key`/`DEEPINFRA_API_KEY` and `LLM_MODEL`. Never print credentials. Live demos/pilots incur provider usage; offline tests do not. TLS verification remains enabled.
- Generated `runs/` and virtual environments are git-ignored and may be absent in a fresh checkout. Preserve existing artifacts; use new output paths for new runs. Scenario seeds do not make hosted LLM generations deterministic.
- Historical external reviews: OpenEnv is integrated; Verifiers/AppWorld are design references, Agent Lightning/AgentGym-RL are possible later LLM-training stacks. They are not additional required system layers or tested integrations.

Run the offline suite from the repository root with the OpenEnv integration environment active:

```bash
python -m unittest experiments_RL.Case_ServiceDesk.Agent_System.test_system experiments_RL.Case_ServiceDesk.Agent_System.test_llm experiments_RL.Case_ServiceDesk.Agent_System.test_batch experiments_RL.Case_ServiceDesk.Agent_System.test_controller experiments_RL.Case_ServiceDesk.Agent_System.test_evidence_controller experiments_RL.Case_ServiceDesk.Agent_System.openenv_service_desk.test_wrapper -v
```
