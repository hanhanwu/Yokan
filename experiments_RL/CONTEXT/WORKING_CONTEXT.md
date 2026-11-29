# RL for enterprise agent reliability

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

## Implemented: service-desk environment and baseline

- Code and instructions: [`Case_ServiceDesk/Agent_System`](../Case_ServiceDesk/Agent_System/README.md).
  - Standard-library Python implementation; runs locally without an LLM, MCP server, or enterprise credentials.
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
- **Validation:** 26 automated tests pass without model API calls: 12 environment/baseline, seven LLM-loop/transport, and seven OpenEnv tests.
  - Scripted coverage includes all four faults and a healthy control across 10 seeds.
  - The four-fault demo succeeds at cost 9 per investigation under the initial illustrative cost model.
  - The live LLM result below covers one seed; no RL-trained policy or generalization result exists yet.
- **Current limits:** local simulator and OpenEnv transport are implemented; Gymnasium adaptation, MCP, container deployment, and RL training remain future work.
  - Evidence references are validated for existence; explanation quality is not graded yet.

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
   - **Use:** study how to represent one incident as a task with tools, metrics, and rewards; keep diagnosis accuracy, repair success, and cost separately measurable. Consider an adapter when adding the LLM investigator.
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
   - **Use:** study its rollout handling and compare fixed versus increasing investigation horizons once we have an LLM policy and enough varied incidents.
   - **Boundary:** its documented setup uses CUDA and a modified verl stack. Defer adoption until we have a specific training question; it is an alternative to evaluate alongside Agent Lightning, not another required layer.

- **Decision:** retain the local simulator and independent evaluator, using the verified OpenEnv wrapper for integration. Borrow Verifiers/AppWorld design ideas and select one LLM training stack later. A standard Gymnasium wrapper remains a separate option for DQN/PPO comparisons.

## Run the first experiment

- From the repository root:
  - Demo: `python3 -m experiments_RL.Case_ServiceDesk.Agent_System.demo`
  - LLM comparison: `python3 -m experiments_RL.Case_ServiceDesk.Agent_System.llm_demo` (uses DeepInfra API credits).
  - Export trajectories: add `--output /tmp/service-desk-trajectories.json`.
  - Tests: `python3 -m unittest experiments_RL.Case_ServiceDesk.Agent_System.test_system experiments_RL.Case_ServiceDesk.Agent_System.test_llm -v`
- For OpenEnv, activate the separate integration virtual environment using the [setup instructions](../Case_ServiceDesk/Agent_System/openenv_service_desk/README.md), then run:
  - Scripted parity: `python -m experiments_RL.Case_ServiceDesk.Agent_System.openenv_service_desk.demo`
  - LLM smoke test: add `--policy llm --fault identity_mapping` (uses DeepInfra API credits).
  - Wrapper tests: `python -m unittest experiments_RL.Case_ServiceDesk.Agent_System.openenv_service_desk.test_wrapper -v`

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
