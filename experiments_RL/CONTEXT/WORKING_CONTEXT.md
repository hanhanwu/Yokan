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
- **Validation:** 12 automated tests pass, including all four faults and a healthy control across 10 seeds.
  - The four-fault demo succeeds at cost 9 per investigation under the initial illustrative cost model.
  - This validates the environment and known-fault baseline; no learned policy or generalization result exists yet.
- **Current limits:** custom `reset`/`step` API; no Gymnasium, OpenEnv, or LLM training integration yet.
  - Evidence references are validated for existence; explanation quality is not graded yet.

## Open Sources Inspection

- **Review date:** November 28, 2026. Reviewed official repository documentation, selected guides, and AppWorld evaluator code; none of these frameworks has been installed or run in this project.
- **Priority:** descending order of usefulness to our next experiments, based on our service-desk case. These are recommendations, not tested compatibility claims.

1. **[OpenEnv](https://github.com/openenv/OpenEnv) — highest priority: environment integration.**
   - **Relevance:** typed actions and observations, reset/step/state interfaces, per-session environments, and optional container deployment fit our resettable investigator environment. The original `meta-pytorch/OpenEnv` URL redirects here.
   - **Use:** build a thin wrapper around `InvestigationEnv`; preserve our evaluator, budgets, and fault isolation. Validate reset behavior and replay the baseline through the client before connecting a trainer.
   - **Boundary:** Gymnasium-style does not mean API-compatible: OpenEnv returns observation objects containing reward and termination rather than our tuple. It still needs a separate training framework. See [the first-environment guide](https://openenv.github.io/OpenEnv/main/guides/first-environment).

2. **[Prime Intellect Verifiers](https://github.com/PrimeIntellect-ai/verifiers) — high priority: LLM tasks and verifiable scoring.**
   - **Relevance:** defines LLM training/evaluation environments and integrates with Prime's training ecosystem. Its task/environment separation and deterministic verification options are useful for diagnosis and repair scoring.
   - **Use:** study how to represent one incident as a task with tools, metrics, and rewards; keep diagnosis accuracy, repair success, and cost separately measurable. Consider an adapter when adding the LLM investigator.
   - **Boundary:** complements or overlaps OpenEnv depending on the chosen training stack; we do not need both immediately. Check the current v1 interfaces rather than copying older tutorials. See [environment and isolated-verification documentation](https://github.com/PrimeIntellect-ai/verifiers/blob/main/docs/v1/env.md).

3. **[Microsoft Agent Lightning](https://github.com/microsoft/agent-lightning) — high relevance later: training an existing LLM investigator.**
   - **Relevance:** its v1 architecture separates a model API gateway, rollout controller, and trainer, allowing an agent to retain its tool loop while model calls and rewards become training data.
   - **Use:** once an LLM investigator works, evaluate routing its model calls through the gateway and reporting our independently computed repair reward; pilot a complete rollout before training.
   - **Boundary:** our scripted policy has no model calls to optimize. The documented trainer uses verl/vLLM and a GPU stack; gateway compatibility does not imply that arbitrary hosted model weights can be trained. See [architecture basics](https://microsoft.github.io/agent-lightning/stable/05-basics/).

4. **[AppWorld](https://github.com/StonyBrookNLP/appworld) — useful now as a design reference; later as another task domain.**
   - **Relevance:** realistic app/API tasks and executable outcome checks show how to evaluate changed application state. Its evaluator compares starting and ending databases and runs task-specific checks.
   - **Use:** borrow task setup, state comparison, and checks for unintended changes. Later, consider an AppWorld-based faulty application to test whether investigation skills transfer.
   - **Boundary:** it supplies app tasks, not our fault-injection and repair benchmark; transfer would require new instrumentation and faults. See [evaluator code](https://github.com/StonyBrookNLP/appworld/blob/main/src/appworld/evaluator.py).

5. **[AgentGym-RL](https://github.com/WooooDyy/AgentGym-RL) — relevant later: multi-turn training methods.**
   - **Relevance:** separates environments, agents, and training; supports PPO/GRPO and other methods. ScalingInter-RL progressively increases the number of interaction turns during training.
   - **Use:** study its rollout handling and compare fixed versus increasing investigation horizons once we have an LLM policy and enough varied incidents.
   - **Boundary:** its documented setup uses CUDA and a modified verl stack. Defer adoption until we have a specific training question; it is an alternative to evaluate alongside Agent Lightning, not another required layer.

- **Decision:** retain the local simulator and independent evaluator. First prototype OpenEnv integration, borrow Verifiers/AppWorld design ideas, and select one LLM training stack later. A standard Gymnasium wrapper remains a separate option for DQN/PPO comparisons.

## Run the first experiment

- From the repository root:
  - Demo: `python3 -m experiments_RL.Case_ServiceDesk.Agent_System.demo`
  - Export trajectories: add `--output /tmp/service-desk-trajectories.json`.
  - Tests: `python3 -m unittest experiments_RL.Case_ServiceDesk.Agent_System.test_system -v`

## Action plan

- **Environment design:** build a resettable faulty application and investigation tools.
  - **Done:** local application, four faults, reset/step actions, independent verification, and an end-to-end scripted baseline.
  - **Reviewed:** the five projects above for design and integration choices; runtime exploration is pending.
  - **Next:** prototype an OpenEnv wrapper and check that baseline outcomes, costs, and resets match the local environment; strengthen state-change checks using AppWorld's design.
- **Experience and rewards:** record investigation trajectories; compare diagnosis and verified-repair rewards.
  - **Started:** trajectory export, action costs, and an initial diagnosis/repair reward.
  - **Next:** generate varied successful and failed investigations; separate outcome measures from reward timing and compare sparse versus dense feedback using the same evaluator. Use Verifiers as a scoring-design reference.
- **Adaptive decisions:** compare rules, bandits for limited choices, DQN, and PPO.
  - **Baseline done; learning planned:** define numeric observations and action encoding for DQN/PPO. Use comparable information and budgets; measure success, cost, and variation across seeds.
- **Agentic RL:** optimize an LLM investigator's multi-turn tool use.
  - **Planned:** add a fixed LLM investigator first; compare a learned controller and LLM policy training as feasible.
  - Evaluate Agent Lightning for retaining the investigator's tool loop; use AgentGym-RL as an alternative and a reference for multi-turn training. Choose one training stack after a small integration experiment.
- **Robustness:** hold out fault mechanisms, application variants, and misleading evidence.
  - **Planned:** add genuinely unseen mechanisms and variants; ID changes alone do not establish generalization. Test changing conditions, explanation support, and reward hacking.
- **Causal RL:** test interventions against known injected mechanisms.
  - **Planned:** compare targeted repairs with matched no-repair controls and check whether causal evidence improves decisions.
- **Multi-agent RL:** introduce specialist investigators, delegation, and evidence sharing.
  - **Planned:** begin with fixed specialist policies, then explore cooperation, competition, trust, and reputation with learning agents.
