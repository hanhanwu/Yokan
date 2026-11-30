# RL for enterprise agent reliability

## Resume here

- **Last updated:** November 29, 2026. This file is the project handoff; read it before continuing, then inspect the relevant source and current git changes.
- **Current milestone:** environment, both investigators, independent evaluator, OpenEnv wrapper, batches, reward comparisons, and the first controller experiment's preparation are implemented. No live RL training campaign has run and no trained investigator checkpoint exists.
- **Completed next steps:** original and improved 15-episode fixed-LLM batches through OpenEnv (four faults plus healthy at seeds 0, 7, 19), 150 controlled reward probes, and five offline reward candidates. Both live batches passed all 15 diagnoses/outcomes with zero provider errors. Improved cost: 8.80 (was 10.33); calls: 100 (was 121); invalid replies: zero (was 12).
  - Focus development on the LLM investigator. Retain the scripted policy as a cheap reference, without developing a separate learning track for it.
  - Labels remain outside model inputs. Logs include final independent replay checks, per-call usage, attempted/completed calls, invalid replies, provider errors, and complete trajectories. Provider-error episodes are censored from investigation reward/outcome means.
- **Next milestone:** user review of the prepared controller and split, then choosing a bounded live training schedule. The user chose **preparation only** in the latest turn; do not run live training until they authorize the next stage. Reward v2 remains terminal +4 for complete success or -1 for investigation failure, minus 0.05 × action cost and 0.02 × completed model calls. It is now connected to controller transitions and independently checked against offline rescoring; the environment retains its original reward.
  - Both current and proposed rewards pass 135/135 specified matched ranking checks. Success-only reward has 48 efficiency ties; a naive +1-per-passing-verification design reverses 15 preferences by rewarding repeated verification.
  - **Engineering fixes completed:** strict provider JSON Schema, local field validation, explicit final-reply example, and authoritative-identity guidance. Identity directory inspection now precedes verification in 3/3 cases; identity cost fell 15 → 8, calls 11 → 6. Directory inspection also adds overhead elsewhere: healthy mean cost 8 → 9, premature closure 10 → 10.33. Both changes were evaluated together; no ablation or generalization claim. Rescoring cannot establish learned behavioral improvement.
- **Working style:** the user wants the full practical workflow and explanations as needed, rather than a long prerequisite course. Keep documentation brief, use bullets/subpoints, and preserve the investigator table and simple diagram.
- **Prepared controller:** tabular Q-learning with a fixed LLM. Eight choices: five inspections, reproduce, verify, or ask the LLM. LLM selects repairs and diagnosis; controller sees coarse public progress, not labels, scenario names, IDs, seed, raw-evidence semantics, or handcrafted diagnosis features. Default `gamma=1`, alpha 0.2; no neural/GPU dependency.
- **Frozen split:** 60 train scenarios (standard/alternate requester/viewer request; seeds 11, 23, 37, 53), 10 validation (renamed/reordered expanded directory; seeds 101, 103), 20 test (combined request/directory changes and deeper retries; seeds 211, 223). Every variant/seed has four faults plus healthy. These are held-out variants of known mechanisms, not unseen mechanisms.
- **Scope of this update:** preparation only: controller, scenario variants, episode-level training/evaluation harness, reward/termination/checkpoint tests, and review artifacts. No live API calls or training campaign were run. Unit tests use fake completions and disposable artificial TD updates. A longer-run scheduler/API budget remains to be chosen and wired after review.

## Goals

- Learn the full RL workflow through practical experiments, building the judgment to apply RL in future work.
  - Learn concepts as needed while building; prioritize understanding the workflow over mastering every detail first.
- Improve how an investigator agent detects failures, finds root causes, tests repairs, and learns from experience.
  - Connect experiments to enterprise reliability work involving application code, configuration, traces, logs, and tools.
- Measure when RL improves investigation accuracy, repair success, and cost compared with simpler policies.

## Environment approach

- Build a small enterprise agent application with several injectable failures, inspectable evidence, and executable repair verification.
  - Train the investigator; keep the target application's behavior fixed within each scenario except for explicit interventions and repairs.
  - Start with a synthetic application and known fault mechanisms, extending the previous `experiments_CausalRL` work beyond recorded incident diagnosis.
- Give the investigator tools to inspect code and evidence, reproduce failures, run diagnostic experiments, apply repairs, and verify results.
  - Keep injected fault labels hidden from the investigator; reveal evidence through its tool calls.
- Make each investigation resettable and reproducible.
  - Restore code, configuration, application data, and fault conditions between episodes.
  - Evaluate supported diagnosis, restored task behavior, regression checks, and investigation cost.
  - Use independent checks to reject repairs that hide errors or bypass the intended task.
- Treat MCP and other agents as possible application components, rather than requirements for the initial environment.

## Investigators

| Investigator | How it chooses its next action | Status |
| --- | --- | --- |
| **Scripted rules** | Follows rules we wrote for known failure patterns | Implemented |
| **Fixed LLM** | Uses the model to interpret evidence and choose actions; no training | Implemented |
| **Contextual bandit** | Learns limited choices, such as which diagnostic test to run | Planned |
| **DQN / PPO policy** | Learns investigation decisions from episode rewards | Planned |
| **LLM with a learned controller** | A learned policy guides tools or when to ask the fixed LLM | Prepared; not trained |
| **RL-trained LLM** | Updates model weights from investigation experience | Later, depending on training resources |
| **Specialist agents** | Multiple investigators delegate and share evidence | Final multi-agent stage |

- These are alternatives to compare on the same environment; specialist cooperation is a later experiment.

## How the system works together

- **Investigator:** chooses evidence-gathering, diagnosis, repair, and verification actions.
- **Our agent environment:** runs the target service-desk application, injects faults, resets scenarios, executes investigation actions, and calculates costs/rewards.
- **Independent evaluator:** checks actual permissions against authoritative requests and directory records, and runs repair regressions. The environment separately grades diagnosis against the hidden injected fault label.
- **OpenEnv:** validates and transports actions and responses, and manages separate environment sessions. It does not decide actions, define correctness, or train policies.
- **Training systems (planned):** use experience and rewards to update a policy or trainable model, then evaluate the updated investigator on held-out scenarios.

```mermaid
flowchart TB
    I["Investigator 1 ... Investigator N"]
    O["OpenEnv"]
    E["Our agent environment"]
    V["Independent evaluator"]
    T["Training system 1 ... Training system N (planned)"]

    I <-->|Actions / feedback| O
    O <-->|Actions / feedback| E
    E <-->|Checks / results| V
    I -.->|Experience and rewards| T
    T -.->|Policy updates| I
```

- **Solid arrows:** investigators act through OpenEnv; our environment executes the service-desk workflow and calls the independent evaluator. Evidence, rewards, and results return along the same path.
- **Dashed arrows:** future training systems use recorded experience to update investigators. The 1 ... N labels indicate multiple alternatives; each investigation uses its own session.
- Separate sessions have independent mutable state, but the local prototype is not a security sandbox. Ground-truth labels and evaluator internals stay outside the model conversation; investigators receive tool evidence and verification results.

## Why use OpenEnv here?

- **Reuse one interface:** connect multiple investigators and compatible training systems to the same environment without rewriting the application or evaluator for each experiment. Each training system may still need its own adapter.
- **Separate execution:** investigators and environments can run in different processes or machines through the client/server connection.
- **Manage sessions:** parallel investigations can have independent resets, repairs, evidence, and budgets; typed schemas validate action formats.
- **Preserve behavior:** parity tests confirm that our wrapper returns the same observations, rewards, and outcomes as direct Python calls on tested scenarios.
- **Without OpenEnv:** both investigators, the evaluator, and future RL training can still use our Python environment directly. This is simpler locally; we would build connection and session-management code ourselves when needed.
- **Tradeoff:** OpenEnv adds dependencies, setup, and communication overhead. Its benefit is reusable integration, not improved diagnoses or automatic learning.

## Implemented: service-desk environment and baseline

- Code and instructions: [`Case_ServiceDesk/Agent_System`](../Case_ServiceDesk/Agent_System/README.md).
  - The core simulator and scripted demo use only the Python standard library. The LLM investigator needs DeepInfra credentials; the optional OpenEnv integration has separate dependencies.
- **Target application:** a deterministic agent resolves identity, checks eligibility and approval, grants access with retry, verifies permissions, and updates a ticket.
  - **Incorrect identity mapping:** resolves the requester to another employee's ID, granting access to the wrong person.
  - **Incorrect role mapping:** grants viewer access when the request requires editor access.
  - **Misleading adapter success:** reports a failed backend grant as successful, so the agent skips its retry and access remains missing.
  - **Premature ticket closure:** marks the ticket completed before granting or verifying access.
  - A healthy control is also available. Seeds vary IDs and workspace; unseen fault mechanisms are not implemented yet.
  - Controller preparation adds explicit requester, requested-role, expanded/renamed-directory, combined-request, and retry-depth variants. Default behavior is preserved; all four faults stay active in each variant. Expanded directories have 21 verification cases rather than the standard 13.
- **Investigation environment:** resettable scenarios with code, configuration, directory, trace, and state inspection.
  - Actions support reproduction, predefined configuration repairs, verification, and final diagnosis with evidence references.
  - Records trajectories, action costs, rewards, and terminal outcomes; injected labels remain evaluator-only.
- **Scripted investigator:** infers the known fault from evidence, applies one repair, reruns the task, and verifies recovery.
  - Verification checks the incident plus 12 combinations of employee, approval, and role, including denied requests and unexpected grants.
  - Repairs are verified on clean replay; live cleanup and arbitrary source-code patches are future work.
- **Fixed LLM investigator:** uses DeepInfra with `deepinfra_api_key` and `LLM_MODEL` from the root `.env` or process environment.
  - Chooses investigation actions through strict provider JSON Schema, with local validation and required evidence summaries even at submission; receives only public observations and tool results. Credentials and selected fault labels are excluded from model input.
  - Prompt guidance compares resolved identity against the authoritative directory before trusting identity correctness; action order remains model-selected. The configured model accepts the schema; other models must support it (no silent unstructured fallback).
  - Records actions, concise evidence summaries, usage, latency, and invalid responses. Limits model calls and investigation cost; no scripted fallback or model-weight updates.
- **OpenEnv wrapper:** optional [local server and typed client](../Case_ServiceDesk/Agent_System/openenv_service_desk/README.md), pinned to OpenEnv 0.15.0 in a separate virtual environment.
  - Both investigators use the same actions through a WebSocket connection; the application and evaluator logic are unchanged.
  - Public session state contains only progress. Fault selection stays in the experiment harness; selected labels and evaluator internals are not exposed through client tools.
- **Last verified:** 57 automated tests passed without model API calls: 12 environment/baseline, ten LLM-loop/transport, eleven batch/reward, fifteen controller/scenario, and nine OpenEnv tests.
  - Scripted coverage includes all four faults and a healthy control across 10 seeds.
  - The four-fault demo succeeds at cost 9 per investigation under the initial illustrative cost model.
  - The latest live LLM batch covers all five scenarios at three seeds; no RL-trained policy or generalization result exists yet.
- **Current limits:** local simulator and OpenEnv transport are implemented; Gymnasium adaptation, MCP, container deployment, and RL training remain future work.
  - Evidence references are validated for existence; explanation quality is not graded yet.

## Source map and experiment rules

| File or directory | Responsibility |
| --- | --- |
| [`application.py`](../Case_ServiceDesk/Agent_System/application.py) | Scenario generation, target application, runtime traces, `evaluate_run()`, and `verify_repair()` |
| [`environment.py`](../Case_ServiceDesk/Agent_System/environment.py) | Investigation actions, reset, budget, initial reward, hidden diagnosis grading, and trajectory recording |
| [`investigator.py`](../Case_ServiceDesk/Agent_System/investigator.py) | Scripted baseline |
| [`llm_investigator.py`](../Case_ServiceDesk/Agent_System/llm_investigator.py) | DeepInfra transport, dotenv loading, JSON action protocol, and bounded LLM loop |
| [`demo.py`](../Case_ServiceDesk/Agent_System/demo.py), [`llm_demo.py`](../Case_ServiceDesk/Agent_System/llm_demo.py) | Existing single-seed demos and JSON reports |
| [`batch.py`](../Case_ServiceDesk/Agent_System/batch.py) | Multi-seed LLM/scripted collection, controlled probes, checkpoints, evaluator replay, and readable summaries |
| [`rewards.py`](../Case_ServiceDesk/Agent_System/rewards.py), [`reward_analysis.py`](../Case_ServiceDesk/Agent_System/reward_analysis.py) | Offline candidates, matched rankings, and cost sensitivity |
| [`test_batch.py`](../Case_ServiceDesk/Agent_System/test_batch.py) | Partial outcomes, provider accounting, replay integrity, and reward incentive checks |
| [`controller.py`](../Case_ServiceDesk/Agent_System/controller.py) | Public progress, tabular Q-learning/checkpoints, direct tools + fixed LLM, and per-decision reward-v2 transitions |
| [`controller_experiment.py`](../Case_ServiceDesk/Agent_System/controller_experiment.py) | Preparation-only CLI, frozen split, episode harness, validation ranking, and final comparison guards |
| [`test_controller.py`](../Case_ServiceDesk/Agent_System/test_controller.py) | Offline variants, leakage/split/checkpoint guards, protocol parity, learner/reward plumbing |
| [`openenv_service_desk/`](../Case_ServiceDesk/Agent_System/openenv_service_desk/README.md) | Typed wrapper, client bridge, temporary local server, demo, and integration tests |
| [`test_system.py`](../Case_ServiceDesk/Agent_System/test_system.py), [`test_llm.py`](../Case_ServiceDesk/Agent_System/test_llm.py) | Core behavior and offline LLM checks |

- **Seed meaning:** controls scenario IDs and workspace, plus fault selection when no fault is explicitly chosen. Explicit four-fault runs keep fault mechanisms fixed across seeds. Simulator seeds do not guarantee deterministic hosted LLM responses.
- **Trace meaning:** ordered tool calls, arguments, and results from the target application's execution. The investigator's actions are recorded separately in its trajectory.
- **Reset/repair meaning:** reset restores the injected fault and clean data. Repair changes predefined configuration; reproduce and verify run fresh requests. This does not clean up incorrect grants in a live system.
- **Independent evaluation:** expected access comes from canonical directory/request data, not the target agent's mappings or success messages. Verification covers the incident plus 12 employee/approval/role cases. Diagnosis is scored separately using the injected label.
- **Initial reward:** `-0.05 × action cost`, plus `+1` at submission for a correct diagnosis with existing evidence references, plus `+3` for explicitly verified recovery after the latest repair. Overall success requires both diagnosis and recovery.
  - Four offline candidates have now been compared; see the latest batch below. An evidence ID's existence does not establish that the explanation is supported.
- **Keep comparisons interpretable:** hold scenarios, available information, action budgets, and independent outcome checks comparable. ID variation is not an unseen failure mechanism.
- **Credentials and artifacts:** read root `.env` settings without printing credentials. Generated `runs/` files and `.venv-openenv/` are git-ignored and may be missing in a fresh checkout; recreate them using the commands below. Use distinct `--output` paths to preserve previous reports.

## First LLM evaluation

- **Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1017`; seed 7; budget 24; maximum 14 model calls per incident.
- **Results:** all four diagnoses and repairs passed the independent evaluator.

| Fault | LLM calls | LLM action cost | Scripted action cost | Invalid LLM replies |
| --- | ---: | ---: | ---: | ---: |
| Incorrect identity mapping | 10 | 14 | 9 | 1 |
| Incorrect role mapping | 6 | 8 | 9 | 0 |
| Misleading adapter success | 7 | 10 | 9 | 0 |
| Premature ticket closure | 8 | 10 | 9 | 1 |

- **What we learned:** the model selected a targeted repair in each case, but spent extra calls inspecting code/configuration and recovered from two malformed replies.
  - In the identity case, it initially claimed the mapping matched the directory before inspecting that directory; verification failures prompted the missing check.
  - The role case skipped a separate reproduction action because verification already performs clean replay. Its lower cost reflects that choice, not evidence of an RL improvement.
- **Artifacts:** [`llm_seed7.json`](../Case_ServiceDesk/Agent_System/runs/llm_seed7.json) contains full results and trajectories; generated runs are git-ignored.
  - Investigation-cost units are separate from provider token usage and estimated charges. This small known-fault test does not establish generalization or explanation quality.

## OpenEnv prototype results

- **Scripted parity:** all four faults pass through the actual local OpenEnv client with identical full trajectories, cost 9, and return 3.55 compared with the original simulator.
  - Direct wrapper tests cover four faults plus healthy across seeds 0, 7, and 19. Real WebSocket tests cover all five scenarios at seed 7.
  - Tests also check reset reproducibility, typed action validation, budget exhaustion, correctable evidence errors, public state, and two independent concurrent sessions.
- **Live LLM smoke test:** the configured model diagnoses and repairs the identity-mapping fault through OpenEnv at seed 7: 10 calls, cost 14, return 3.30, one corrected malformed reply.
  - Other fault families have not yet been evaluated with live LLM calls through OpenEnv. Transport parity does not require identical generated text across model runs.
- **Artifacts:** [`openenv_scripted_seed7.json`](../Case_ServiceDesk/Agent_System/runs/openenv_scripted_seed7.json) and [`openenv_llm_seed7.json`](../Case_ServiceDesk/Agent_System/runs/openenv_llm_seed7.json).
- **Follow-up completed:** the three-seed LLM batch and reward probes below. Training remains pending user discussion.

## Controller preparation — November 29, 2026

- Details and review plan: [README controller preparation](../Case_ServiceDesk/Agent_System/README.md#controller-preparation--review-before-training).
- **User direction:** eventually compare learned-controller + fixed LLM and RL-trained LLM, starting with the controller. The user explicitly selected **preparation only** for this turn, reviewing the controller and split before training. No live API calls or training campaign were run; no trained checkpoint was saved.
- **Prepared decisions:** direct inspect of any of five artifacts, reproduce, verify, or ask the unchanged LLM for its next action. Only the LLM selects repairs and submits diagnosis. Raw tool evidence is forwarded when the controller acts directly. Untrained zero-Q/tied states ask the LLM; fake-client tests establish exact fixed-LLM message/trajectory parity.
- **Observation abstraction:** budget/call/decision buckets, inspected-artifact mask, current verification status (invalidated by repair), repair-seen flag, last tool, ticket status, requested role, approval. No scenario/fault label, seed, identifier, evaluator internals, or hardcoded mechanism detector. Coarse public features are not guaranteed Markov and do not teach semantic diagnosis; no optimality claim.
- **Learning mechanics:** tabular Q-learning with alpha 0.2, gamma 1, backward TD updates from complete training episodes only. Reward v2 is charged per actual executed cost/completed model reply, with one terminal outcome term; controller return is checked against independent episode rescoring. Provider errors censor the whole episode and block updates. Action-budget 24, call cap 14, controller-decision cap 48.
- **Split:** train 60; validation 10; test 20. Variant names/seeds above are evaluator-only. Each includes all four known faults + healthy. Test variants change composition and transient-retry depth, not fault mechanisms. Standard scenario behavior is preserved; named variants are selected in the harness/server constructor, not exposed in client reset/state.
- **Checkpoint/evaluation protections:** validation selects complete frozen runs by success first, cost second, calls third; test episodes cannot select or train weights. Checkpoint save/load includes schema, Q values, counts, and exploration RNG state. Final comparison requires one frozen checkpoint per policy, epsilon zero, all test scenarios, equal model/budgets/transport, and rejects an untrained checkpoint labeled as trained. Provider-interrupted scenarios are censored across the matched comparison.
- **Planned report:** fresh improved fixed LLM vs untrained controller + same LLM vs trained controller + same LLM. Include complete success, diagnosis, verified outcome, action cost, model calls, invalid replies, tokens, reward, provider errors, and cost on common successful scenarios. Do not reuse historical 15-episode metrics as if they measured the new test split.
- **Artifacts:** [preparation manifest](../Case_ServiceDesk/Agent_System/runs/controller_preparation_20261129/manifest.json), [untrained checkpoint](../Case_ServiceDesk/Agent_System/runs/controller_preparation_20261129/untrained_controller.json). Manifest records source hashes and split definitions; checkpoint has empty Q table, zero training episodes/updates. Both are git-ignored and created by the preparation-only command below.
- **Checks:** 57 offline tests pass. New tests cover all six variants × five fault/control labels × three seeds, independent recovery checks, direct/remote controller tools, public feature provenance, exact untrained parity, reward sums and limits, provider censoring, split guards, validation-only selection, and checkpoint save/load. Unit-only TD updates use fake completions/artificial transitions and are discarded; they are not reported as an RL training result.
- **Next after review:** choose a bounded episode/API-call budget and learning-seed schedule, run a real-model handoff smoke check, then orchestrate train/validate/frozen-test evaluation. Training, long-run scheduling, and performance claims remain outstanding.

## Improved baseline and current reward v2 — November 29, 2026

- Details: [improved baseline and current recommendation](../Case_ServiceDesk/Agent_System/README.md#improved-baseline-and-current-reward-recommendation).
- Strict provider schema + local validation and complete final-reply example address protocol errors; authoritative-directory guidance addresses delayed identity evidence. Both engineering changes were tested together, keeping model, evaluator, costs, budgets, and seeds fixed. No reward feedback or training was added to the investigator.
- **Same 15 episodes:** 15/15 correct diagnoses and verified outcomes, zero provider errors, no healthy-case repairs. Mean action cost 10.33 → 8.80 (14.8% lower); calls 121 → 100 (17.4% fewer); invalid replies 12 → 0; tokens 271,714 → 170,990.
  - Identity: directory before first verification 0/3 → 3/3; all seeds cost 15 → 8 and calls 11 → 6.
  - Other improved mean costs: role 8, adapter 8.67, premature closure 10.33, healthy 9. Added directory inspection has a tradeoff: premature closure was 10 and healthy was 8. No claim of improvement in every scenario or isolation of each change's effect.
  - Improved usage: 164,781 prompt + 6,209 completion tokens. Provider-reported estimated-cost sum: 0.00572113024. A separate one-completion schema smoke check is excluded from batch totals and saved separately.
- **Current candidate `gated_cost_v2`:** `R = (4 if success else -1) - 0.05*action_cost - 0.02*completed_model_calls`.
  - Remove v1's extra `-0.05*invalid_replies`: constrain formatting in the interface and optimize complete, efficient investigation. Invalid replies remain recorded and incur call costs; 14 invalid replies without actions yield -1.28 and cannot succeed. Reconsider a special penalty if remaining semantic/action errors warrant it.
  - Keep the same complete-success definition (including explicit verification after latest repair), cost weights, failure/call-limit treatment, and provider-error censoring. No reward specifically for directory inspection; no per-verification income. Evidence semantic support is still ungraded.
  - V2 passes 135/135 matched controlled preferences. With zero invalid replies in the improved batch, v1 and v2 assign identical returns there. Rescoring both live batches with v2 gives mean 3.322 → 3.427; this reflects cost/call changes under one fixed scoring rule.
  - At budget 24 and 14 calls, conservative success lower bound is 2.52 versus failure at most -1. Coefficients remain proposed, not optimized. Per-action/call penalties and terminal outcome sum to the stated undiscounted return; trainer discount/truncation handling remains undecided.
- **Artifacts:** [improved trajectories](../Case_ServiceDesk/Agent_System/runs/batch_llm_improved_20261129.json), [readable report](../Case_ServiceDesk/Agent_System/runs/batch_llm_improved_20261129.md), [before/after and reward analysis](../Case_ServiceDesk/Agent_System/runs/reward_analysis_improved_20261129.json), [schema smoke](../Case_ServiceDesk/Agent_System/runs/schema_smoke_improved_20261129.json). Originals below remain intact. All generated artifacts are git-ignored.
- `reward_analysis --baseline <original.json> --live <improved.json> --controls <controls.json> --output <new-analysis.json>` validates matching batch settings and scenario keys and computes a paired comparison. Current code retains v1 and adds v2; original artifact scores are not overwritten.

## Original batch and initial reward v1 — November 29, 2026

- Full explanation, results table, formulas, reasons, and commands: [Agent_System README, batch evaluation](../Case_ServiceDesk/Agent_System/README.md#batch-evaluation-and-reward-experiments).
- **Live model:** `deepseek-ai/DeepSeek-V4.1-Flash-1017`, unchanged prompt/model, OpenEnv transport, budget 24, max calls 14; all four faults and healthy controls across seeds 0, 7, 19.
  - 15/15 correct diagnoses and verified outcomes; no healthy-case repairs; zero provider errors.
  - Mean action cost 10.33; 121 attempted/completed calls; 12 invalid replies (eight missing `evidence_summary`, four malformed JSON), all at final submission and corrected on the next call.
  - Identity mapping: cost 15 and 11 calls in every seed; directory inspection follows unsuccessful verification. Other mean costs: role 8.67, adapter 10, premature closure 10, healthy 8.
  - Usage: 265,787 prompt + 5,927 completion = 271,714 tokens. Provider-reported estimated-cost sum: 0.00729929088; not an independently verified bill.
- **Controlled probes:** 150 hand-authored trajectories, including 87 failures; authors know labels, so these are incentive probes rather than LLM results. Compare efficient completion against extra inspection, all repairs, wrong repair/diagnosis, diagnosis only, missing verification/evidence, repeated verification, and exhausted budget.
  - Current and recommended rewards satisfy 135/135 specified pair preferences. Success-only has 48 ties; naive dense verification bonuses reverse 15 pairs. Current partial-credit reward assigns positive returns to 57 failed investigations, by design; this alone does not make it incorrect.
- **Initial candidate (historical v1, superseded by v2 above):** `R = (4 if success else -1) - 0.05*action_cost - 0.02*completed_model_calls - 0.05*invalid_replies`.
  - Prefer complete diagnosis plus verified outcome; penalize waste and malformed replies; avoid per-verification income. Healthy cases need no repair. Provider errors get no investigation reward rather than a failure penalty.
  - Cost/call/invalid penalties accrue per action/reply, outcome reward at submission or policy budget/call limit. Future training must define discount/truncation handling; current comparison is undiscounted episode rescoring.
  - Coefficients are design choices, not optimized. Success remains above failure at action weights 0.02, 0.05, 0.10 on these records; current 24-cost/14-call limits also give a conservative success lower bound of 1.82 for the proposed weights.
  - Limit: success checks evidence reference existence, not semantic explanation support. No claim that rescoring improves policy behavior; no RL training has occurred.
- **Artifacts (git-ignored):** [`batch_llm_20261129.json`](../Case_ServiceDesk/Agent_System/runs/batch_llm_20261129.json), [readable live report](../Case_ServiceDesk/Agent_System/runs/batch_llm_20261129.md), [`reward_controls_20261129.json`](../Case_ServiceDesk/Agent_System/runs/reward_controls_20261129.json), [`reward_analysis_20261129.json`](../Case_ServiceDesk/Agent_System/runs/reward_analysis_20261129.json).

## Open Sources Inspection

- **Review date:** November 28, 2026. Reviewed official documentation, selected guides, and AppWorld evaluator code. OpenEnv 0.15.0 is now installed and tested locally; the other four projects remain inspection-only.
- **Priority:** descending order of usefulness to our next experiments, based on our service-desk case. These are recommendations, not tested compatibility claims.

1. **[OpenEnv](https://github.com/openenv/OpenEnv) — highest priority: environment integration.**
   - **Relevance:** typed actions and observations, reset/step/state interfaces, per-session environments, and optional container deployment fit our resettable investigator environment. The original `meta-pytorch/OpenEnv` URL redirects here.
   - **Use:** a thin wrapper around `InvestigationEnv` is implemented and validated; use it to collect investigations while preserving our evaluator, budgets, and fault isolation. Connect a trainer after reward experiments.
   - **Boundary:** Gymnasium-style does not mean API-compatible: OpenEnv returns observation objects containing reward and termination rather than our tuple. It still needs a separate training framework. See [the first-environment guide](https://openenv.github.io/OpenEnv/main/guides/first-environment).

2. **[Prime Intellect Verifiers](https://github.com/PrimeIntellect-ai/verifiers) — high priority: LLM tasks and verifiable scoring.**
   - **Relevance:** defines LLM training/evaluation environments and integrates with Prime's training ecosystem. Its task/environment separation and deterministic verification options are useful for diagnosis and repair scoring.
   - **Use:** study how to represent one incident as a task with tools, metrics, and rewards; keep diagnosis accuracy, repair success, and cost separately measurable. Consider an adapter if we choose its LLM training/evaluation stack.
   - **Boundary:** complements or overlaps OpenEnv depending on the chosen training stack; we do not need both immediately. Check the current v1 interfaces rather than copying older tutorials. See [environment and isolated-verification documentation](https://github.com/PrimeIntellect-ai/verifiers/blob/main/docs/v1/env.md).

3. **[Microsoft Agent Lightning](https://github.com/microsoft/agent-lightning) — high relevance later: training an existing LLM investigator.**
   - **Relevance:** its v1 architecture separates a model API gateway, rollout controller, and trainer, allowing an agent to retain its tool loop while model calls and rewards become training data.
   - **Use:** evaluate routing the LLM investigator's model calls through the gateway and reporting our independently computed repair reward; pilot a complete rollout before training.
   - **Boundary:** DeepInfra inference is currently a fixed-model baseline. The documented trainer uses verl/vLLM and a GPU stack; gateway compatibility does not imply that arbitrary hosted model weights can be trained. See [architecture basics](https://microsoft.github.io/agent-lightning/stable/05-basics/).

4. **[AppWorld](https://github.com/StonyBrookNLP/appworld) — useful now as a design reference; later as another task domain.**
   - **Relevance:** realistic app/API tasks and executable outcome checks show how to evaluate changed application state. Its evaluator compares starting and ending databases and runs task-specific checks.
   - **Use:** borrow task setup, state comparison, and checks for unintended changes. Later, consider an AppWorld-based faulty application to test whether investigation skills transfer.
   - **Boundary:** it supplies app tasks, not our fault-injection and repair benchmark; transfer would require new instrumentation and faults. See [evaluator code](https://github.com/StonyBrookNLP/appworld/blob/main/src/appworld/evaluator.py).

5. **[AgentGym-RL](https://github.com/WooooDyy/AgentGym-RL) — relevant later: multi-turn training methods.**
   - **Relevance:** separates environments, agents, and training; supports PPO/GRPO and other methods. ScalingInter-RL progressively increases the number of interaction turns during training.
   - **Use:** study its rollout handling and compare fixed versus increasing investigation horizons once we have a trainable LLM policy and enough varied incidents.
   - **Boundary:** its documented setup uses CUDA and a modified verl stack. Defer adoption until we have a specific training question; it is an alternative to evaluate alongside Agent Lightning, not another required layer.

- **Decision:** retain the local simulator and independent evaluator, using the verified OpenEnv wrapper for integration. Borrow Verifiers/AppWorld design ideas and select one LLM training stack later. A standard Gymnasium wrapper remains a separate option for DQN/PPO comparisons.

## Run and verify

- From the repository root:
  - Demo: `python3 -m experiments_RL.Case_ServiceDesk.Agent_System.demo`
  - LLM comparison: `python3 -m experiments_RL.Case_ServiceDesk.Agent_System.llm_demo` (uses DeepInfra API credits).
  - Export trajectories: add `--output /tmp/service-desk-trajectories.json`.
  - Tests: `python3 -m unittest experiments_RL.Case_ServiceDesk.Agent_System.test_system experiments_RL.Case_ServiceDesk.Agent_System.test_llm -v`
- For OpenEnv, activate the separate integration virtual environment using the [setup instructions](../Case_ServiceDesk/Agent_System/openenv_service_desk/README.md), then run:
  - Scripted parity: `python -m experiments_RL.Case_ServiceDesk.Agent_System.openenv_service_desk.demo`
  - LLM smoke test: add `--policy llm --fault identity_mapping` (uses DeepInfra API credits).
  - Wrapper tests: `python -m unittest experiments_RL.Case_ServiceDesk.Agent_System.openenv_service_desk.test_wrapper -v`
- Full 57-test suite with the integration environment active:
  - `python -m unittest experiments_RL.Case_ServiceDesk.Agent_System.test_system experiments_RL.Case_ServiceDesk.Agent_System.test_llm experiments_RL.Case_ServiceDesk.Agent_System.test_batch experiments_RL.Case_ServiceDesk.Agent_System.test_controller experiments_RL.Case_ServiceDesk.Agent_System.openenv_service_desk.test_wrapper -v`
- Prepare controller artifacts only (no credentials, model calls, or training):
  - `python3 -m experiments_RL.Case_ServiceDesk.Agent_System.controller_experiment --output experiments_RL/Case_ServiceDesk/Agent_System/runs/controller_preparation_20261129`
- Setup reminders:
  - If missing, create `.venv-openenv` under `Case_ServiceDesk/Agent_System` and install `requirements-openenv.txt` there; OpenEnv is pinned to 0.15.0. Full commands are in the linked setup instructions.
  - LLM demos read `deepinfra_api_key` (or `DEEPINFRA_API_KEY`) and `LLM_MODEL` from the root `.env` or process environment. They incur provider usage; offline tests do not.
  - OpenEnv integration tests bind temporary loopback ports. Restricted execution environments may require network permission even though the tests make no external API calls.
  - DeepInfra transport keeps TLS verification enabled, with `/etc/ssl/cert.pem` as a fallback when macOS Python lacks its default CA file.

## Action plan

- **Environment design:** build a resettable faulty application and investigation tools.
  - **Done:** local application, four faults, investigation tools, independent verification, both baseline policies, and an OpenEnv wrapper with parity/isolation tests and a live LLM smoke test.
  - **Reviewed:** all five projects above; OpenEnv runtime exploration is complete for this local prototype.
  - **Next:** strengthen state-change checks using AppWorld's design as we expand scenarios.
- **Experience and rewards:** record investigation trajectories; compare diagnosis and verified-repair rewards.
  - **Done:** original and improved three-seed LLM batches, 150 controlled probes, independent final replay, five offline reward candidates, matched rankings/comparison, and limited cost sensitivity.
  - **Prepared:** v2 is wired into per-decision controller rewards with gamma 1, terminal/call/budget limits, provider censoring, and independent sum checks. No behavioral improvement is established by rescoring or plumbing tests.
  - **Next:** review the controller/split and choose the live training schedule/budget; user selected preparation only for this turn.
- **Adaptive decisions:** compare rules, bandits for limited choices, DQN, and PPO.
  - **Done — scripted investigator:** rules diagnose and repair the four known fault families; serves as the comparison baseline.
  - **To do — contextual-bandit investigator:** learn limited choices, such as selecting the next diagnostic test; evaluate its limitations on multi-step investigations.
  - **To do — DQN and PPO investigators:** define numeric observations and action encoding, then train policies to select investigation actions from episode rewards.
  - Compare policies using comparable information and budgets; measure diagnosis accuracy, verified repair success, cost, and variation across seeds.
- **Agentic RL:** optimize an LLM investigator's multi-turn tool use.
  - **Done — fixed LLM investigator:** all four faults and healthy controls pass through OpenEnv at seeds 0, 7, 19. No model weights are updated.
  - **Engineering improvement done:** schema-constrained replies and identity-evidence guidance remove observed invalid replies and reduce cost in the matched rerun. Some cases inspect extra evidence; unseen mechanisms and harder variants remain untested.
  - **Next — discuss training target:** reduce remaining overhead while preserving complete success, or expand task difficulty first. Use the improved fixed LLM as the new before-training baseline.
  - **Prepared — LLM with a learned controller:** public inputs, eight workflow choices, tabular learner, variant/split generation, reward-v2 integration, and episode/checkpoint/test-comparison harness. Training remains pending user review; no trained checkpoint or performance result exists.
  - **To do — RL-trained LLM investigator:** optimize model weights from multi-turn investigation rewards, subject to available training resources and trainable model access.
  - Evaluate Agent Lightning for retaining the investigator's tool loop; use AgentGym-RL as an alternative and a reference for multi-turn training. Choose one training stack after a small integration experiment.
- **Robustness:** hold out fault mechanisms, application variants, and misleading evidence.
  - **Planned:** add genuinely unseen mechanisms and variants; ID changes alone do not establish generalization. Test changing conditions, explanation support, and reward hacking.
- **Causal RL:** test interventions against known injected mechanisms.
  - **Planned:** compare targeted repairs with matched no-repair controls and check whether causal evidence improves decisions.
- **Multi-agent RL:** introduce specialist investigators, delegation, and evidence sharing.
  - **To do — specialist investigators:** introduce identity, policy, and integration specialists with fixed policies first; evaluate delegation and evidence sharing.
  - **To do — learning specialists:** explore cooperation, competition, trust, and reputation. These are experiments to compare, not a requirement to deploy every investigator together.
