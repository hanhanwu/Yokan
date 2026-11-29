# RL for enterprise agent reliability

## Resume here

- **Last updated:** November 28, 2026. This file is the project handoff; read it before continuing, then inspect the relevant source and current git changes.
- **Current milestone:** the synthetic service-desk application, scripted investigator, fixed LLM investigator, independent evaluator, and local OpenEnv wrapper are implemented. No RL policy has been trained.
- **Next milestone:** experience generation and reward design. Build a batch experiment runner for scripted and fixed LLM investigations, covering all four faults plus healthy controls across several seeds.
  - Suggested initial seeds: 0, 7, and 19. Record diagnosis, verified repair success, action cost, model calls, invalid replies, token usage, and provider errors separately.
  - Preserve per-episode trajectories and produce a readable comparison summary. Keep provider failures separate from investigation failures, and keep fault labels outside model inputs.
  - Then compare reward definitions against the same independent outcome metrics. Rescoring fixed-policy trajectories helps inspect incentives; showing that rewards improve behavior requires training a policy later.
- **Working style:** the user wants the full practical workflow and explanations as needed, rather than a long prerequisite course. Keep documentation brief, use bullets/subpoints, and preserve the investigator table and simple diagram.
- **Scope of this update:** documentation only. Batch evaluation and reward comparisons are not implemented yet; the results below are previous validated runs.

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
| **LLM with a learned controller** | A learned policy guides choices such as tools or stopping | Planned comparison |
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
- **Investigation environment:** resettable scenarios with code, configuration, directory, trace, and state inspection.
  - Actions support reproduction, predefined configuration repairs, verification, and final diagnosis with evidence references.
  - Records trajectories, action costs, rewards, and terminal outcomes; injected labels remain evaluator-only.
- **Scripted investigator:** infers the known fault from evidence, applies one repair, reruns the task, and verifies recovery.
  - Verification checks the incident plus 12 combinations of employee, approval, and role, including denied requests and unexpected grants.
  - Repairs are verified on clean replay; live cleanup and arbitrary source-code patches are future work.
- **Fixed LLM investigator:** uses DeepInfra with `deepinfra_api_key` and `LLM_MODEL` from the root `.env` or process environment.
  - Chooses investigation actions through JSON; receives only public observations and tool results. Credentials and selected fault labels are excluded from model input.
  - Records actions, concise evidence summaries, usage, latency, and invalid responses. Limits model calls and investigation cost; no scripted fallback or model-weight updates.
- **OpenEnv wrapper:** optional [local server and typed client](../Case_ServiceDesk/Agent_System/openenv_service_desk/README.md), pinned to OpenEnv 0.15.0 in a separate virtual environment.
  - Both investigators use the same actions through a WebSocket connection; the application and evaluator logic are unchanged.
  - Public session state contains only progress. Fault selection stays in the experiment harness; selected labels and evaluator internals are not exposed through client tools.
- **Last verified:** 26 automated tests passed without model API calls: 12 environment/baseline, seven LLM-loop/transport, and seven OpenEnv tests.
  - Scripted coverage includes all four faults and a healthy control across 10 seeds.
  - The four-fault demo succeeds at cost 9 per investigation under the initial illustrative cost model.
  - The live LLM result below covers one seed; no RL-trained policy or generalization result exists yet.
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
| [`openenv_service_desk/`](../Case_ServiceDesk/Agent_System/openenv_service_desk/README.md) | Typed wrapper, client bridge, temporary local server, demo, and integration tests |
| [`test_system.py`](../Case_ServiceDesk/Agent_System/test_system.py), [`test_llm.py`](../Case_ServiceDesk/Agent_System/test_llm.py) | Core behavior and offline LLM checks |

- **Seed meaning:** controls scenario IDs and workspace, plus fault selection when no fault is explicitly chosen. Explicit four-fault runs keep fault mechanisms fixed across seeds. Simulator seeds do not guarantee deterministic hosted LLM responses.
- **Trace meaning:** ordered tool calls, arguments, and results from the target application's execution. The investigator's actions are recorded separately in its trajectory.
- **Reset/repair meaning:** reset restores the injected fault and clean data. Repair changes predefined configuration; reproduce and verify run fresh requests. This does not clean up incorrect grants in a live system.
- **Independent evaluation:** expected access comes from canonical directory/request data, not the target agent's mappings or success messages. Verification covers the incident plus 12 employee/approval/role cases. Diagnosis is scored separately using the injected label.
- **Initial reward:** `-0.05 × action cost`, plus `+1` at submission for a correct diagnosis with existing evidence references, plus `+3` for explicitly verified recovery after the latest repair. Overall success requires both diagnosis and recovery.
  - These rewards have not been compared with alternatives. An evidence ID's existence does not establish that the explanation is supported.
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
- **Next:** generate varied successful and failed investigations, expand controls/seeds, and compare reward designs before introducing a trainer.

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
- Full 26-test suite with the integration environment active:
  - `python -m unittest experiments_RL.Case_ServiceDesk.Agent_System.test_system experiments_RL.Case_ServiceDesk.Agent_System.test_llm experiments_RL.Case_ServiceDesk.Agent_System.openenv_service_desk.test_wrapper -v`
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
  - **Started:** scripted and LLM trajectory export, action costs, and an initial diagnosis/repair reward.
  - **Next:** generate varied successful and failed investigations; separate outcome measures from reward timing and compare sparse versus dense feedback using the same evaluator. Use Verifiers as a scoring-design reference.
- **Adaptive decisions:** compare rules, bandits for limited choices, DQN, and PPO.
  - **Done — scripted investigator:** rules diagnose and repair the four known fault families; serves as the comparison baseline.
  - **To do — contextual-bandit investigator:** learn limited choices, such as selecting the next diagnostic test; evaluate its limitations on multi-step investigations.
  - **To do — DQN and PPO investigators:** define numeric observations and action encoding, then train policies to select investigation actions from episode rewards.
  - Compare policies using comparable information and budgets; measure diagnosis accuracy, verified repair success, cost, and variation across seeds.
- **Agentic RL:** optimize an LLM investigator's multi-turn tool use.
  - **Done — fixed LLM investigator:** live four-fault evaluation passes for seed 7; the OpenEnv identity-fault smoke test also passes. No model weights are updated.
  - **Next — expand baseline evaluation:** test more seeds and healthy controls, inspect failed or inefficient investigations, and identify a concrete behavior to improve.
  - **To do — LLM with a learned controller:** train tool-selection, delegation, or stopping decisions while keeping the LLM weights fixed.
  - **To do — RL-trained LLM investigator:** optimize model weights from multi-turn investigation rewards, subject to available training resources and trainable model access.
  - Evaluate Agent Lightning for retaining the investigator's tool loop; use AgentGym-RL as an alternative and a reference for multi-turn training. Choose one training stack after a small integration experiment.
- **Robustness:** hold out fault mechanisms, application variants, and misleading evidence.
  - **Planned:** add genuinely unseen mechanisms and variants; ID changes alone do not establish generalization. Test changing conditions, explanation support, and reward hacking.
- **Causal RL:** test interventions against known injected mechanisms.
  - **Planned:** compare targeted repairs with matched no-repair controls and check whether causal evidence improves decisions.
- **Multi-agent RL:** introduce specialist investigators, delegation, and evidence sharing.
  - **To do — specialist investigators:** introduce identity, policy, and integration specialists with fixed policies first; evaluate delegation and evidence sharing.
  - **To do — learning specialists:** explore cooperation, competition, trust, and reputation. These are experiments to compare, not a requirement to deploy every investigator together.
