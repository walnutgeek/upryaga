# Recurrent Self-Improving Harnesses: The State of the Art

## Overview

The past two years have produced a coherent body of work on harnesses and agent architectures that improve themselves across runs — not just performing better on a single task, but genuinely getting smarter at the loop level over time. The work ranges from lightweight inference-time reflection loops, through harness-level code rewriting, to meta-systems that recursively modify their own improvement procedure. The landscape maps cleanly onto a progression of increasing ambition: *reflect → rewrite tools → rewrite the harness → rewrite the improvement engine itself*.

***

## The Foundational Concepts

### Verbal Reinforcement: Reflexion (NeurIPS 2023)

Reflexion, from Shinn et al., is the entry point for most practitioners. Rather than updating model weights, the system reinforces agent behavior through **linguistic feedback**. After a task attempt the agent generates a verbal self-critique — a natural-language reflection on what went wrong — stores it in an episodic memory buffer, and conditions the next attempt on that stored reflection. The loop is: attempt → evaluate → reflect → retry. The improvement is harness-level: no gradient descent, no fine-tuning. On HumanEval coding, Reflexion pushed pass@1 from ~80% (GPT-4 baseline) to 91%. This benchmark result made the pattern widely adopted; most agentic frameworks now offer first-class reflection loop support.[^1][^2][^3][^4]

The important insight Reflexion demonstrated is that **failure is structured data**. The harness that captures and re-injects failure information is doing work that the model alone cannot do.

### RISE: Multi-Turn Introspection as an MDP (NeurIPS 2024)

RISE (Recursive IntrospEction, CMU/UC Berkeley) takes the next step: rather than designing reflection behavior through prompting, RISE **trains** models to introspect via fine-tuning. The key insight is framing single-turn tasks as multi-turn MDPs — the initial prompt is the starting state, and each subsequent attempt is a transition where the agent observes its previous failure and acts to correct it. RISE trains models using on-policy RL-inspired rollouts, creating agents that can genuinely improve across turns on novel problems not seen in training. RISE attained a 17.7% improvement for Llama2-7B over 5-turn introspection and 23.9% improvement with larger capable models, and the gains scaled with model capability without disrupting single-turn performance.[^5][^6][^7]

Where Reflexion is a harness technique applicable at runtime to any model, RISE is a **training procedure** that bakes multi-turn self-correction into model weights — making recurrent improvement a native capability rather than an external scaffolding trick.

***

## Harness-Level Code Rewriting

### ADAS: Meta Agent Search (ICLR 2025 Outstanding Paper)

Automated Design of Agentic Systems (ADAS), from Shengran Hu, Cong Lu, and Jeff Clune, is the first systematic framework for treating **agent design itself as a search problem**. The meta agent iteratively programs new agents in code, tests them on real tasks, adds the results to a growing archive, and uses that archive to inform the next iteration. Because agents are represented as code in a Turing-complete language, the search space in principle includes any possible agentic behavior — novel prompts, tool use patterns, reasoning pipelines, workflow combinations. Agents invented by Meta Agent Search maintained superior performance even when transferred across domains and models, demonstrating generalization that hand-designed agents typically lack. ADAS was awarded Outstanding Paper at ICLR 2025.[^8][^9][^10][^11]

### Gödel Agent (UCSB / Peking University, 2024)

The Gödel Agent, named after the Gödel Machine theoretical framework from AI safety literature, takes recurrent improvement to a self-referential extreme. The agent modifies its own **logic** — including the code responsible for deciding what to modify. It uses an LLM to analyze performance, propose changes to its reasoning pipeline, and evaluate whether changes improved outcomes. The self-referential quality is key: the modification engine can modify itself. The Gödel Agent demonstrated meaningful improvements on coding, science, and math tasks without predefined optimization routines.[^12][^1]

### Darwin Gödel Machine / DGM (Sakana AI + UBC, May 2025)

DGM combined the Gödel Agent's self-modification concept with an evolutionary twist inspired by Darwinian selection. Rather than a single agent deciding what to change, DGM maintains a **population of agent variants**. Each generation introduces mutations — changes to architecture, prompts, or tool use — and the best-performing variants survive and seed the next generation. The result is an expanding archive of diverse agents that enables open-ended exploration of the agent design space, avoiding local optima that single-path improvement often falls into.[^13][^14]

DGM's results on real benchmarks were striking: starting from an initial agent achieving 20.0% on SWE-bench, DGM automatically improved to 50.0% through self-modification, with no human guidance on what to optimize. On Polyglot (multi-language coding), performance rose from 14.2% to 30.7%, significantly outperforming hand-designed agent baselines. Code is open-source at [github.com/jennyzzt/dgm](https://github.com/jennyzzt/dgm).[^14][^13]

The paper validated two components as both necessary: self-improvement and open-ended exploration. Ablating either degraded performance significantly, meaning DGM without its evolutionary archive converges prematurely.[^14]

***

## Meta-Harness: Automated Harness Engineering

### Meta-Harness (Stanford, arXiv March 2026)

The most directly relevant paper for a harness builder: Meta-Harness (Yoonho Lee, Roshen Nair, Qizheng Zhang, Kangwook Lee, Omar Khattab, Chelsea Finn) asks whether harness optimization itself can be automated end-to-end. The outer-loop system searches over harness code by running an **agentic proposer** that accesses the source code, scores, and full uncompressed execution traces of all prior harness candidates through a shared filesystem.[^15][^16]

The critical design choice is giving the proposer raw execution traces rather than summaries. This enables causal debugging: the system can trace exactly which harness component caused which failure and propose targeted rewrites. Results:[^17]

- **Text classification**: +7.7 points over a state-of-the-art context management baseline while using 4x fewer context tokens[^15]
- **Retrieval-augmented math reasoning**: a single discovered harness improved IMO-level accuracy by 4.7 points on average across five held-out models never seen during optimization[^18]
- **Agentic coding**: discovered harnesses surpassed best hand-engineered baselines on TerminalBench-2[^19]

The cross-model generalization result is particularly important: the discovered harness worked better on models it never trained against, suggesting the optimization found structural improvements rather than model-specific hacks.[^20]

### Auto Agent (inspired by Karpathy's Autoresearch Loop)

Karpathy's autoresearch loop applied the harness-self-improvement loop to ML training code — writing and running training scripts, evaluating results, and iterating. Auto Agent applies the same loop to a **different target: the agent harness itself** (prompts, tools, orchestration). It uses a meta-agent and a task agent connected to benchmarks via an adapter, running many parallel sandboxes to evaluate harness iterations using results and reasoning traces. The insight is that every domain arguably needs a slightly different harness, and manual tuning doesn't scale — so the loop should tune the harness domain-specifically on empirical feedback.[^21]

***

## Memory-Driven Continuous Improvement

### MemRL (Shanghai Jiao Tong University, January 2026)

MemRL addresses the persistent tension between stable reasoning and continuous learning without weight updates. Its architecture **decouples frozen LLM reasoning from plastic episodic memory** that evolves via reinforcement learning. The Two-Phase Retrieval mechanism first filters memories by semantic relevance, then re-ranks by learned Q-values that reflect actual task utility from past feedback. This is critical: standard RAG retrieves what's similar; MemRL retrieves what's *useful*, which are often different things.[^22][^23]

The practical result is that failure experiences compound: when a task fails, the harness assigns a critic LLM to analyze the execution trace, updates Q-values for the retrieved memories downward, and generates a failure-reflection that informs future retrievals. MemRL outperformed RAG and other memory baselines on HLE, BigCodeBench, ALFWorld, and Lifelong Agent Bench. Importantly, this is runtime improvement — no fine-tuning required.[^24][^25]

### Ralph Loop + MemRL Integration

An engineering synthesis of these ideas defines the **Ralph Loop** — a monolithic agent loop philosophy arguing that a robust single-agent loop beats premature multi-agent complexity. The loop structure is: Observe → Think → Act → Get Feedback. When the agent fails, the harness captures the error, reassembles the context with the error as feedback, and "throws it back on the wheel" for another pass. The harness binds the agent's working directory to Git, creating auto-checkpoints before high-risk operations and auto-rolling back after sustained failures. Combined with MemRL-style Q-value memory, the system accumulates actionable improvement signals across sessions rather than starting fresh each time.[^24]

***

## The Metacognitive Frontier: HyperAgents

### HyperAgents (Meta / UBC / Edinburgh, March 2026)

HyperAgents represents the current state of the art in recurrent self-improvement research. The problem it solves: both ADAS and DGM face a **fixed meta-level ceiling** — the mechanism that generates improvements is itself hand-crafted and static. If the meta-agent is bad at improving, nothing improves it. HyperAgents resolves this by merging the task agent and the meta agent into **a single, self-referential, fully editable program** (DGM-H). The entire system — including the logic that generates improvements — lives in one mutable codebase. The system can rewrite its own improvement rules without requiring a separate higher-order optimizer, resolving the infinite regress problem.[^26][^27][^28][^29]

Four metacognitive capabilities emerge from this architecture: the system invents new tool creation strategies, discovers novel refinement policies, autonomously builds persistent memory infrastructure (recognizing that memory is a prerequisite for sustained improvement), and develops exploration strategies that transfer across unrelated domains.[^30][^26]

Results across four domains:[^28]
- **Coding (Polyglot)**: continued improvement over DGM
- **Paper review**: 0.0 → 0.710 score, beating AI-Scientist-v2 baseline
- **Robotics reward design**: significant gains
- **Olympiad-level math grading**: cross-domain transfer from improvements learned in robotics

The cross-domain transfer result is the headline: improvements learned in one domain (robotics) accelerated learning in an entirely different one (math grading). The system developed **domain-general meta-level skills** — memory management, prompt engineering, performance tracking, exploration strategies — that compound and transfer. Code: [github.com/facebookresearch/Hyperagents](https://github.com/facebookresearch/Hyperagents).[^30]

***

## Self-Improving via Self-Play

### SWE-RL / SSR (Meta FAIR, December 2025)

Self-play SWE-RL (SSR) applies a different improvement mechanism: instead of harness rewriting, it generates **its own training curriculum** from raw codebases. A single LLM plays two roles in a self-play loop: a bug-injector that introduces bugs of increasing complexity, and a solver that repairs them, with each bug formally specified by a test patch. No human-labeled issues or tests are required — the harness creates training signal from any sandboxed repository. The self-play loop achieved +10.4 points on SWE-bench Verified and +7.8 on SWE-Bench Pro, consistently outperforming human-data baselines. The generator-verifier structure means the harness difficulty self-calibrates: as the solver improves, the injector must introduce more complex bugs to maintain the training signal.[^31][^32]

### AlphaEvolve (Google DeepMind, May 2025)

AlphaEvolve is an evolutionary coding agent that improves algorithms by making direct changes to code, using an evolutionary framework with automated evaluators as the improvement signal. It orchestrates an ensemble of LLMs — Gemini Flash for breadth, Gemini Pro for depth — and maintains a diverse pool of candidate algorithms, iteratively selecting, mutating, and evaluating. Applied to Google's internal infrastructure, it improved data center scheduling, found circuit design simplifications, and accelerated the training of the models underpinning AlphaEvolve itself — a genuine self-referential improvement loop at the infrastructure level.[^33][^34]

***

## Theoretical Unification: The GVU Operator

An arXiv paper (December 2025) attempts a formal unification of the entire self-improvement landscape. It models agents as flows parameterized by computational resource, governed by a **Generator-Verifier-Updater (GVU) operator**. The self-improvement coefficient κ is defined as the Lie derivative of a capability functional along the agent's evolution trajectory. The central result (the Variance Inequality) gives a sufficient condition for κ > 0 (i.e., for improvement to occur): the combined noise of generation and verification must be small relative to the gradient signal. This framework unifies STaR, SPIN, Reflexion, GANs, and AlphaZero as specific topological realizations of the GVU operator that satisfy the Variance Inequality through different mechanisms (filtration, adversarial discrimination, or grounding in formal systems).[^35]

The practical implication: **the quality of the verifier is the binding constraint on the self-improvement rate**. Noisy, inconsistent, or gameable verification ceilings the whole loop regardless of generator quality.

***

## Landscape at a Glance

| System | Org | What Improves | Mechanism | Model Weights Change? | Key Result |
|--------|-----|--------------|-----------|----------------------|------------|
| Reflexion | Harvard/MIT | Agent behavior | Verbal RL (episodic memory) | No | 91% HumanEval pass@1[^2] |
| RISE | CMU | Model's introspection | RL fine-tuning | Yes | +17.7% (7B model, 5 turns)[^7] |
| ADAS / Meta Agent Search | UBC | Agent architecture | Meta-agent programs new agents in code | No | ICLR 2025 Outstanding Paper[^36] |
| Gödel Agent | UCSB | Agent logic incl. modification engine | Self-referential code rewriting | No | Coding/science/math gains[^12] |
| Darwin Gödel Machine | Sakana/UBC | Agent codebase | Evolutionary archive + self-modification | No | 20% → 50% on SWE-bench[^13] |
| Meta-Harness | Stanford | Harness code itself | Outer-loop agent proposes harness rewrites | No | +7.7 pts, 4x token reduction[^15] |
| MemRL | SJTU | Episodic memory quality | Runtime RL on Q-values | No | Outperforms RAG across 4 benchmarks[^23] |
| HyperAgents | Meta/UBC | Improvement procedure itself | Metacognitive self-modification | No | Cross-domain transfer; paper review 0→0.710[^28] |
| SWE-RL / SSR | Meta FAIR | Model via self-play curriculum | Bug-inject/solve self-play | Yes | +10.4 pts SWE-bench Verified[^32] |
| AlphaEvolve | DeepMind | Algorithm code | Evolutionary coding agent | No | Improved Google infra + its own training[^34] |

***

## Design Implications for Building a Self-Improving Harness

The research converges on several principles relevant to a builder entering this space:

**The verifier is the bottleneck.** Every self-improvement loop requires a signal about whether things got better or worse. The GVU theory formalizes this, but practitioners encounter it immediately: without a reliable, non-gameable verifier, the generator optimizes the score, not the quality. Investing in verifier design — ideally a battery of orthogonal evaluators, not a single score — is the highest-leverage starting point.[^35]

**Separate the improvement target from the improvement mechanism.** Meta-Harness improves harness code; DGM improves agent code; MemRL improves memory retrieval policy; AlphaEvolve improves algorithm code. HyperAgents is the first to make the improvement mechanism itself the improvement target. These are distinct architectural choices with different risk profiles — the more self-referential the loop, the higher the gain potential but also the higher the instability risk during early optimization.

**Raw execution traces beat summaries.** Meta-Harness's key design decision — giving the proposer access to uncompressed raw logs rather than LLM-generated summaries — enabled causal debugging that summary-based approaches miss. This is expensive (tokens) but structurally necessary for reliable improvement attribution.[^16][^20]

**Open-ended exploration prevents premature convergence.** DGM's ablation showed clearly that removing the evolutionary archive of diverse agent variants caused performance to plateau significantly earlier. A recurrent improvement harness that hill-climbs from a single parent will converge to a local optimum. Maintaining an archive of diverse stepping stones — even failed ones — preserves the ability to escape.[^14]

**Failure experiences are more valuable than success at inference time.** MemRL's analysis shows that failure-driven Q-value updates have larger downstream impact than success reinforcement. Architecturally, this means the failure-capture-and-reflect path in the harness deserves more engineering attention than the success path, which is typically where most effort goes.[^24]

**Memory is a prerequisite, not a feature.** HyperAgents autonomously invented persistent memory infrastructure when none was provided — the system recognized that without memory, improvement signals decay and the loop cannot compound. Any self-improving harness that lacks durable cross-session memory will plateau quickly regardless of the quality of its improvement mechanism.[^30]

---

## References

1. [Agents That Build Themselves: The Rise of Self-Improving AI](https://kkit.dev/blog/agents-that-build-themselves-self-improving-ai) - AI agents are learning to optimize their own code, discover new tools, and accumulate skills over ti...

2. [Reflexion: language agents with verbal reinforcement learning](https://neurips.cc/virtual/2023/poster/70114) - This iterative process of trial, error, self-reflection, and persisting memory enables the agent to ...

3. [Reflexion: language agents with verbal reinforcement learning](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html) - Concretely, Reflexion agents verbally reflect on task feedback signals, then maintain their own refl...

4. [Better Ways to Build Self-Improving AI Agents - Yohei Nakajima](https://yoheinakajima.com/better-ways-to-build-self-improving-ai-agents/) - The simplest form of self-improvement is reflection at inference time: Reflexion (Shinn et al., 2023...

5. [Teaching Language Model Agents How to Self-Improve - arXiv](https://arxiv.org/abs/2407.18219) - In this paper, we develop RISE: Recursive IntroSpEction, an approach for fine-tuning LLMs to introdu...

6. [Recursive Introspection: Teaching Language Model Agents How to ...](https://proceedings.neurips.cc/paper_files/paper/2024/hash/639d992f819c2b40387d4d5170b8ffd7-Abstract-Conference.html) - Our experiments show that RISE enables Llama2, Llama3, and Mistral models to improve themselves with...

7. [Teaching Language Model Agents How to Self-Improve](https://neurips.cc/virtual/2024/poster/96089) - RISE attains a 17.7% improvement for LLaMa2-7B over the course of 5-turn introspection (outperformin...

8. [Automated Design of Agentic Systems - Emergent Mind](https://www.emergentmind.com/topics/automated-design-of-agentic-systems-adas) - Self-Reflection and Self-Improvement: Allows agents to rerun, critique, and refine their own answers...

9. [Automated Design of Agentic Systems: A new paradigm for agents?](https://wandb.ai/byyoung3/ml-news/reports/Automated-Design-of-Agentic-Systems-A-new-paradigm-for-agents---Vmlldzo5MTUzNTI1) - The Automated Design of Agentic Systems (ADAS) is a unique approach in AI that enables the creation ...

10. [[2408.08435] Automated Design of Agentic Systems - arXiv](https://arxiv.org/abs/2408.08435) - We describe a newly forming research area, Automated Design of Agentic Systems (ADAS), which aims to...

11. [Paper page - Automated Design of Agentic Systems - Hugging Face](https://huggingface.co/papers/2408.08435) - We formulate a new research area, Automated Design of Agentic Systems (ADAS), which aims to automati...

12. [Gödel Agent: A Self-Referential Framework for Agents Recursively ...](https://arxiv.org/html/2410.04444v1) - A self-evolving framework inspired by the Gödel machine, enabling agents to recursively improve them...

13. [Introducing The Darwin Gödel Machine: AI that improves itself by ...](https://x.com/SakanaAILabs/status/1928272612431646943) - The Darwin Gödel Machine (DGM) is a self-improving agent that can modify its own code. Inspired by e...

14. [The Darwin Gödel Machine: AI that improves itself by rewriting its ...](https://sakana.ai/dgm/) - The Darwin Gödel Machine is a self-improving coding agent that rewrites its own code to improve perf...

15. [Meta-Harness: End-to-End Optimization of Model Harnesses - arXiv](https://arxiv.org/abs/2603.28052) - Together, these results show that richer access to prior experience can enable automated harness eng...

16. [Meta-Harness: End-to-End Optimization of Model Harnesses - ArXivIQ](https://arxiviq.substack.com/p/meta-harness-end-to-end-optimization) - Meta-Harness demonstrates that allowing an agent to causally debug its own uncompressed execution hi...

17. [Meta-Harness: End-to-End Optimization of Model Harnesses - arXiv](https://arxiv.org/html/2603.28052v1) - In this paper, we ask whether this process itself can be automated. A natural starting point is rece...

18. [Stanford: Self improving Meta-Harness : r/LocalLLaMA - Reddit](https://www.reddit.com/r/LocalLLaMA/comments/1shyczh/stanford_self_improving_metaharness/) - ... harness that auto corrects its agentic mistakes and improves performance and uses less context: ...

19. [Meta-Harness: End-to-End Optimization of Model Harnesses](https://huggingface.co/papers/2603.28052) - Together, these results show that richer access to prior experience can enable automated harness eng...

20. [The Code Around the Model Matters More Than You Think - LinkedIn](https://www.linkedin.com/pulse/code-around-model-matters-more-than-you-think-automating-binod-kumar-w5wlc) - Their system, Meta-Harness, automates the optimization of what they call the "harness" — the code th...

21. [Self Improving Agents in 5 Minutes - YouTube](https://www.youtube.com/watch?v=RoaPvj9Ovug) - Auto Agent: Self-Improving AI Harnesses Inspired by Karpathy's Auto-Research Loop ... LLM training s...

22. [MemRL: Self-Evolving Agents via Runtime Reinforcement Learning ...](https://arxiv.org/abs/2601.03192) - To address these challenges, we propose MemRL, a non-parametric approach that evolves via reinforcem...

23. [MemRL: Self-Evolving Agents with Episodic Memory - Emergent Mind](https://www.emergentmind.com/papers/2601.03192) - The paper presents a framework that uses non-parametric reinforcement learning to update episodic me...

24. [Building Self-Evolving AI Agents with Ralph Loop and MemRL](https://datasciocean.com/en/ai-concept/harness-engineering/) - Master AI Agent system engineering with the Model + Harness + Context framework. Explore the Ralph L...

25. [MemRL outperforms RAG on complex agent benchmarks without ...](https://venturebeat.com/technology/memrl-outperforms-rag-on-complex-agent-benchmarks-without-fine-tuning) - MemRL separates stable reasoning from dynamic memory, giving AI agents continual learning abilities ...

26. [Meta AI's New Hyperagents Don't Just Solve Tasks—They Rewrite ...](https://www.marktechpost.com/2026/03/23/meta-ais-new-hyperagents-dont-just-solve-tasks-they-rewrite-the-rules-of-how-they-learn/) - AI hyperagents enable metacognitive self-modification to improve both task performance and the syste...

27. [HyperAgents — Self-Improving AI Agents | Meta](https://hyperagents.agency) - HyperAgents by Meta Research: self-referential AI agents that unify task and meta agents for metacog...

28. [HyperAgents: AI That Learns How to Learn | Meta's Self-Improving Breakthrough](https://www.youtube.com/watch?v=ZSEElXXOVvY) - Meta just published HyperAgents — self-referential AI agents that don't just get better at tasks, th...

29. [Meta AI's New Hyperagents Don't Just Solve Tasks—They Rewrite ...](https://www.marktechpost.com/2026/03/23/meta-ais-new-hyperagents-dont-just-solve-tasks-they-rewrite-the-rules-of-how-they-learn/?amp) - AI hyperagents enable metacognitive self-modification to improve both task performance and the syste...

30. [Self-Improving AI Agents: The 2026 Guide | Articles | o-mega](https://o-mega.ai/articles/self-improving-ai-agents-the-2026-guide) - Discover how self-improving AI agents that rewrite code and evolve strategies are shifting from rese...

31. [Training Superintelligent Software Agents with Meta FAIR - YouTube](https://www.youtube.com/watch?v=5MnWP_Rhujw) - Discover Self-play SWE-RL (SSR), a groundbreaking training paradigm from researchers at Meta FAIR, U...

32. [Toward Training Superintelligent Software Agents through Self-Play SWE-RL](https://arxiv.org/abs/2512.18552) - While current software agents powered by large language models (LLMs) and agentic reinforcement lear...

33. [AlphaEvolve: A coding agent for scientific and algorithmic discovery](https://arxiv.org/abs/2506.13131) - In this white paper, we present AlphaEvolve, an evolutionary coding agent that substantially enhance...

34. [AlphaEvolve: A Gemini-powered coding agent for designing ...](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) - New AI agent evolves algorithms for math and practical applications in computing by combining the cr...

35. [[2512.02731] Self-Improving AI Agents through Self-Play - arXiv](https://arxiv.org/abs/2512.02731) - We extend the moduli-theoretic framework of psychometric batteries to the domain of dynamical system...

36. [ADAS - Shengran Hu](https://www.shengranhu.com/ADAS/) - In this work, we describe a newly forming research area Automated Design of Agentic Systems (ADAS), ...

