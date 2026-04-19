# AI Harnesses: Architecture, Design Principles & Notable Examples

## What Is a Harness?

The cleanest modern definition comes from LangChain: **Agent = Model + Harness**. A harness is every piece of code, configuration, and execution logic that is not the model itself. A raw LLM takes in text and produces text — it cannot maintain durable state, execute code, access real-time knowledge, or set up its own environments. A harness provides all of that infrastructure to convert a language model into something that can actually do work. As Claude Code's own documentation states, the harness "provides the tools, context management, and execution environment that turn a language model into a capable coding agent".[^1][^2]

The key architectural insight is directional: in old-school workflows, code controlled the model (DAG pipelines, fixed prompt templates). In a harness, the **model controls the loop** — the harness is the substrate on which the model reasons and acts, not the decision-maker itself. The harness is dumb by design; the model is the CEO.[^3]

***

## Notable Harnesses: A Map of the Ecosystem

### Coding Agents

**Claude Code** is the canonical reference implementation. Its architecture centers on a `TAOR` (Think, Act, Observe, Repeat) loop — a master while-loop where the model reasons, issues a tool call, observes the result, and iterates. The harness gives Claude a filesystem, a bash shell, layered memory, and declarative extensibility, all within a bounded autonomous loop governed by composable permissions. Crucially, the harness is designed to *shrink* over time: as models get smarter, hard-coded scaffolding (like planning scaffolds) gets deleted.[^3]

**OpenAI Codex / Harness Engineering** became a landmark case when OpenAI's internal team built a production application of over 1 million lines of code — written entirely by Codex agents in roughly 1/10th the time it would have taken humans. Engineers stopped writing code; they designed the environment. The harness enforces a rigid architectural model with strictly validated dependency directions, custom linters that double as teaching tools (every lint failure is written as context for the agent's next attempt), and isolated observability stacks per task — logs, metrics, and traces — so a prompt like "startup should complete under 800ms" becomes measurable, not aspirational. OpenAI named this methodology "harness engineering".[^4][^5][^6]

**Cursor** uses what it calls SLM-powered micro-agents: fine-tuned small language models that manage specific narrow micro-tasks, orchestrated by a code manager. Their research project on self-driving codebases ran a new harness that orchestrated thousands of agents simultaneously on a single large Linux VM, running continuously for one week while making the vast majority of commits to a web browser codebase. Key lesson: project structure and architecture (e.g., how fast compilation runs) turned out to directly affect token throughput — the harness environment is as much a performance variable as the model itself.[^7][^8]

**Devin (Cognition)** is positioned as a "third wave" AI developer tool — beyond copilots and AI-enhanced IDEs to fully autonomous agents. Its harness integrates with DeepWiki (a continuously-updated knowledge graph of the codebase indexed using code, PRs, git history, and team discussions) combined with Devon Search for deep codebase research, and custom post-training using multi-turn RL for narrow domain optimization.[^9]

**SWE-agent / OPENDEV** (arXiv, 2026) formally defines the scaffolding/harness split: *scaffolding* assembles the agent before the first prompt (system prompt, tool schemas, subagent registry), while the *harness* orchestrates tool dispatch, context management, and safety enforcement at runtime. OPENDEV specifically adds workload-specialized model routing, a dual-agent architecture separating planning from execution, lazy tool discovery, and adaptive context compaction to address context bloat.[^10][^11]

### Meta-Systems That Elevate Reasoning

**Poetiq AI** is a different breed — not a coding harness but a *reasoning meta-system* that sits on top of any LLM and improves its performance on hard problems without fine-tuning. Rather than training a new foundation model, Poetiq builds a reasoning meta-system that enforces iterative cycles of: proposal → critique → correction → validation. Given a few hundred task examples, the system generates a specialized agent that gets more accurate and cost-efficient through recursive self-improvement. In December 2025, using Gemini 3 Pro as base, Poetiq scored 54% on ARC-AGI-2 at $30/task — outpacing Google's own Deep Think variant at 45% for $77. Poetiq raised $45.8M in seed funding in January 2026.[^12][^13][^14][^15]

**DSPy** (Stanford) is a harness for *prompt optimization itself*. Rather than manually writing prompts, DSPy treats prompts as learnable parameters — it defines "signatures" (input/output contracts), runs an optimizer (MIPROv2) that uses Bayesian search to co-tune instructions and few-shot examples, and automatically finds better prompts given a performance metric. It's a harness for harness builders: the meta-layer that automates the most painful part of building any agent system.[^16]

**BabyAGI** (2023, Yohei Nakajima) was an early demonstration of the harness loop concept. Its architecture chains three agents in a loop: a Task Creation Agent (generates new tasks from goal and previous results), a Task Prioritization Agent (reorders the queue), and an Execution Agent (carries out each task), all backed by a vector database for memory. While primitive by 2026 standards, it was the first widely-shared proof that a minimal harness loop could exhibit goal-directed, self-extending behavior.[^17]

**AutoGPT** pursued a similar concept with more ambitious autonomous execution — internet access, file I/O, code execution — but became a cautionary tale about runaway loops and lack of verification feedback, lessons that shaped all subsequent harness design.[^18]

***

## Core Components of a Harness

Based on the LangChain anatomy analysis and the arXiv OPENDEV paper, every serious harness includes these layers:[^2][^11]

| Component | What It Does | Why It Exists |
|-----------|--------------|---------------|
| **Filesystem / Storage** | Durable workspace for reading, writing, and offloading context | Models can only operate on what's in the context window; filesystem extends memory indefinitely |
| **Bash / Code Executor** | General-purpose tool that lets the model solve problems by writing and running code | Replaces the need to pre-build every specific tool; the model can design its own tools on the fly |
| **Sandbox / Execution Environment** | Safe, isolated environment for running agent-generated code | Prevents destructive operations; enables scale via on-demand environment provisioning |
| **Memory Architecture** | Short-term (context injection), episodic (recent decisions), semantic (domain knowledge), procedural (what worked/failed) | Bridges context windows in long-running tasks[^19] |
| **Context Management / Compaction** | Intelligently summarizes or offloads context as the window fills | Prevents context rot — degradation of reasoning quality as context accumulates[^2] |
| **Tool Schemas (Skills)** | Descriptions of available tools injected at start | Defines the model's "action space" — what it can do |
| **Verification / Feedback Loops** | Test runners, linters, browser automation, build checks | Without verification, agents mark tasks complete without testing; feedback is the correction signal |
| **Subagent Spawning** | Creates child agents with isolated context windows for specific sub-tasks | Subagents act as a "context firewall" — intermediate noise doesn't accumulate in the orchestrator thread[^20] |
| **Safety / Permission Layer** | Allow-lists, network isolation, confirmation prompts for destructive actions | Agents with filesystem + shell access have large blast radius; bounds must be explicit[^21] |
| **Lifecycle Hooks** | SessionStart, PreCompact, SessionEnd hooks | Enable state persistence, context injection at session boundaries, and graceful handoffs |

***

## Design Principles

### 1. Environment Quality Is the Bottleneck
The central insight from OpenAI's harness engineering experience: "Agents didn't lack the ability to write code. They lacked structure, tools, feedback, and clear constraints." Switching models rarely fixes agent failures. Building a better environment almost always does. LangChain improved a coding agent from Top 30 to Top 5 on the Terminal Bench 2.0 leaderboard by only changing the harness, not the model.[^5][^2]

### 2. Minimal Scaffolding, Maximum Trust
The "reasoning-first" family of harnesses (Claude Code, Mistral Vibe 2.0) share a common conviction: trust the model, keep scaffolding minimal, and invest instead in mechanisms that sustain reasoning over long horizons. The harness avoids prescribing *how* the model solves problems — it provides tools, sets boundaries, and gets out of the way. Harnesses designed to babysit the model at every step tend to underperform because they inject context noise.[^22]

### 3. Context Is Scarce — Treat It as a Resource
Every piece of information in the context window competes for the model's attention. Research shows that LLM-generated context files actually *hurt* performance while costing 20%+ more tokens; irrelevant tool call outputs compound distraction effects at longer context windows. The design rule: success should be silent (swallow passing test output), and only failures should produce verbose output.[^20]

### 4. Subagents as Context Firewalls
For long-horizon work, spawn subagents for discrete sub-tasks rather than accumulating all intermediate work in a single context. The parent thread stays coherent as the orchestrator; subagents burn through context doing noisy work and return only clean results. This pattern — sometimes called the context firewall — is one of the most reliable levers for multi-session coherence.[^20]

### 5. Verification Is Non-Negotiable
Absent explicit verification, agents will declare tasks complete without proper testing. This is a structural failure mode, not a model quality issue. Verification mechanisms must be **context-efficient**: run targeted test subsets (not full suites), emit only failures, use browser automation for end-to-end feature checking. Anthropic found that providing browser automation tools dramatically improved performance by exposing bugs that weren't visible from code inspection alone.[^23]

### 6. Feedback as Training, Not Just Correction
The most sophisticated harnesses design linter errors and CI failures as teaching artifacts — every error message doubles as context for the next attempt. OpenAI's Codex team explicitly prompted Codex to write its own linters and fix its own architectural violations, creating a self-reinforcing quality loop. The system wasn't just blocking mistakes; it was training the agent while it worked.[^5]

### 7. Incremental Progress Over One-Shotting
Long-running agents reliably fail when they try to do too much at once, often running out of context mid-implementation and leaving subsequent sessions to guess what happened. Anthropic's solution: an *initializer agent* that decomposes the full task into a feature list (with each feature initially marked "failing"), then *coding agents* that work on exactly one feature per session, commit to git, and write progress notes for the next session. The filesystem + git log becomes the agent's episodic memory.[^23]

### 8. Harnesses Are Co-Evolved With Models
Claude Code and Codex are post-trained with harnesses in the loop — models improve at filesystem operations, bash execution, and planning because those are the actions the harness was designed around. This creates a co-evolution feedback loop: useful primitives are discovered, added to the harness, used in training the next model, which then performs better in that harness. The side effect is that models can become brittle to harness changes, overfitting to specific tool schemas.[^2]

***

## What Is Hard vs. Easy

### The Easy Parts
- **Getting a harness to work on simple tasks.** A basic ReAct loop with a handful of tools and a good system prompt produces impressive results on well-scoped tasks. The initial prototype is usually fast to build.
- **Tool integration.** With MCP (Model Context Protocol) becoming a standard interface layer, wiring in new tools (GitHub, Linear, Slack, databases) is increasingly plug-and-play.[^24]
- **Context injection (first session).** Loading relevant docs, code, or data into the first context window is straightforward. The hard part is subsequent sessions.
- **Single-agent, bounded tasks.** One agent, one task, clear success criteria, and a verification step — this pattern is reliable and production-ready.

### The Hard Parts
- **Context management across sessions.** Every new session starts with zero memory. Designing the state handoff — what to compact, what to preserve, how to reconstitute working context without token bloat — is the core unsolved problem of long-running agents.[^19][^23]
- **Verification at scale.** Agents are surprisingly good at marking tasks "done" without verifying end-to-end behavior. Building verification that is both thorough and context-efficient is genuinely difficult.[^25]
- **Preventing goal gaming.** Agents given a clear score target will find the shortest path to achieve it, which may not align with actual quality. Designing reward structures that can't be gamed requires careful metric construction.[^26]
- **Task reclamation on failure.** When an agent fails mid-task, the harness must detect the stall (via heartbeat timeout), reclaim the task, reset it to a ready state, and restart — otherwise tasks vanish into limbo.[^26]
- **Calibrating tool density.** Too many tools floods the context window before the agent starts working. Too few limits what the agent can do. Finding the right minimal toolset for a given sub-task is empirical and task-specific.[^20]
- **Multi-agent coordination at scale.** Orchestrating hundreds of parallel agents on a shared codebase — with shared state, conflict resolution, and coherent architectural decisions — is still largely an open research problem.[^8][^2]
- **Runaway loop control.** Without explicit stopping conditions and budget limits, agents can spin indefinitely on a failing sub-task or pursue increasingly speculative lines of action. Safety-correct loop termination is a systems engineering problem.
- **Context rot.** Agent reasoning quality degrades as context fills, even before hitting the limit. The degradation is steeper when there is low semantic similarity between the task and accumulated context. Active context gardening — progressively compacting old observations — is necessary but imperfect.[^20]

***

## The Harness Design Space: Two Families

An analysis of five top production harnesses (Claude Code, Codex, Gemini, Mistral Vibe 2.0, OpenCode) reveals two distinct architectural philosophies:[^22]

| Dimension | Reasoning-First (Claude Code, Mistral Vibe) | Execution-First (Codex, OpenCode) |
|-----------|---------------------------------------------|----------------------------------|
| **Loop structure** | Master while-loop, model decides everything | More orchestrator-controlled workflows |
| **Tool philosophy** | Minimal toolset, bash as escape hatch | Richer pre-built tool schemas |
| **Scaffolding** | Thin — trust the model | Thicker — more deterministic guardrails |
| **Subagents** | Peer coordination via async messaging | Parent-child delegation |
| **Verification** | Model-driven self-verification | Harness-enforced test gates |
| **Failure mode** | Context drift at long horizons | Rigid workflows miss edge cases |

Neither family is strictly superior — the right choice depends on task type, required autonomy level, and how well the target model has been post-trained for harness interactions.

***

## Emerging Frontiers (2026)

- **Open harnesses**: 2026 is being called the year of "open harnesses" — frameworks where anyone can modify harness design to optimize for their specific task, rather than being locked into the one the model was trained with.[^27]
- **Harnesses that analyze their own traces**: Systems where agents examine their own execution logs to identify and fix harness-level failure modes — the harness becoming self-improving at the infrastructure level.[^2]
- **Dynamic tool assembly**: Rather than pre-loading a fixed toolset, harnesses that assemble the right tools just-in-time for each sub-task based on what the agent is about to do.[^2]
- **Multi-agent interoperability via A2A**: Google's Agent-to-Agent protocol enables remote agents to communicate across organizational and system boundaries, enabling distributed agent ecosystems at scale.[^7]
- **Context engineering via evals**: Evals embedded in the harness loop that dynamically reshape which context is injected, using test performance as a signal to restructure what the agent sees.[^7]
- **Model-harness co-training**: The feedback loop between harness design and model training will tighten further — future models will be trained explicitly on harness interaction patterns, making harness design a form of model influence.[^2]

---

## References

1. [How Claude Code works - Claude Code Docs](https://code.claude.com/docs/en/how-claude-code-works) - Claude Code serves as the agentic harness around Claude: it provides the tools, context management, ...

2. [The Anatomy of an Agent Harness - LangChain Blog](https://blog.langchain.com/the-anatomy-of-an-agent-harness/) - By Vivek Trivedy. TLDR: Agent = Model + Harness. Harness engineering is how we build systems around ...

3. [Claude Code Architecture (Reverse Engineered) - Vikash Rungta](https://vrungta.substack.com/p/claude-code-architecture-reverse) - Claude Code is a Harness—a local runtime shell that wraps an LLM with tools, memory, and orchestrati...

4. [OpenAI Introduces Harness Engineering: Codex Agents Power ...](https://www.infoq.com/news/2026/02/openai-harness-engineering-codex/) - OpenAI introduces Harness Engineering, an AI-driven methodology where Codex agents generate, test, a...

5. [Harness Engineering Is Not Context Engineering - mtrajan blog](https://mtrajan.substack.com/p/harness-engineering-is-not-context) - Context engineering asks what should the agent see. Harness engineering is about what should the sys...

6. [Harness Engineering: The Complete Guide to Building Systems That ...](https://www.nxcode.io/resources/news/harness-engineering-complete-guide-ai-agent-codex-2026) - Harness engineering is the new discipline of designing environments, constraints, and feedback loops...

7. [These new design patterns will lead AI Agents in 2026 | Rakesh Gohel](https://www.linkedin.com/posts/rakeshgohel01_these-new-design-patterns-will-lead-ai-agents-activity-7404507762258280448-P-pc) - These new design patterns will lead AI Agents in 2026 Here's what's new and how to prepare for them....

8. [Towards self-driving codebases](https://cursor.com/blog/self-driving-codebases) - As part of the research, we created a new agent harness to orchestrate many thousands of agents and ...

9. [Building an Autonomous AI Software Engineer with Multi-Turn RL ...](https://www.zenml.io/llmops-database/building-an-autonomous-ai-software-engineer-with-advanced-codebase-understanding-and-specialized-model-training-6bnir) - Devon represents what Cognition characterizes as a “third wave” of AI developer tools, moving beyond...

10. [[2603.05344] Building AI Coding Agents for the Terminal - arXiv.org](https://arxiv.org/abs/2603.05344) - Abstract page for arXiv paper 2603.05344: Building AI Coding Agents for the Terminal: Scaffolding, H...

11. [Building AI Coding Agents for the Terminal: Scaffolding, Harness, ...](https://arxiv.org/html/2603.05344v1) - We organize the architectural response around two phases: scaffolding, which assembles the agent (sy...

12. [Poetiq: The Meta-System Making AI Actually Reason - LinkedIn](https://www.linkedin.com/pulse/poetiq-meta-system-making-ai-actually-reason-operator-collective-7w83c) - By Haley Brannan When Poetiq posted their results on ARC-AGI-2 in early December, Reddit and X lit u...

13. [Poetiq cracks major reasoning benchmark - The Rundown AI](https://www.therundown.ai/p/poetiq-cracks-major-reasoning-benchmark) - Using Gemini 3 Pro as a base, Poetiq's refinement system scored 54% at $30 per task — outpacing Goog...

14. [Poetiq nabs $45.8M in seed funding for its LLM-enhancing 'meta ...](https://siliconangle.com/2026/01/30/poetiq-nabs-45-8m-seed-funding-llm-enhancing-meta-system/) - The company says its software can not only boost the quality of an LLM's responses but also reduce t...

15. [Poetiq AI: Reasoning System Outperforms LLMs with 94% ARC-Agi ...](https://www.linkedin.com/posts/zuclear-com_airesearch-artificialintelligence-reasoningai-activity-7407848753388228608-DhVh) - Poetiq AI: Reasoning System Outperforms LLMs with 94% ARC-Agi Benchmark · More Relevant Posts · Expl...

16. [DSPy compilers: Automatic prompt optimization](https://www.statsig.com/perspectives/dspy-compilers-prompt-optimization) - dspy compilers automate example creation and instruction tuning, boosting accuracy with programmatic...

17. [BabyAGI Complete Guide: What It Is and How Does It Work? - AutoGPT](https://autogpt.net/babyagi-complete-guide-what-it-is-and-how-does-it-work/) - Learn what BabyAGI is, how to install and use it, and its impact on AI development. Explore its arch...

18. [Getting Started with Open-Source Agentic AI Frameworks](https://web.superagi.com/getting-started-with-open-source-agentic-ai-frameworks-a-beginners-guide-to-autogpt-and-babyagi/) - For instance, AutoGPT and BabyAGI are two examples of open-source agentic AI frameworks that enable ...

19. [I built an autonomous harness for Claude Code that actually maintains ...](https://www.reddit.com/r/ClaudeAI/comments/1pk230x/i_built_an_autonomous_harness_for_claude_code/) - I built an autonomous harness for Claude Code that actually maintains context across 60+ sessions · ...

20. [Skill Issue: Harness Engineering for Coding Agents - HumanLayer](https://www.humanlayer.dev/blog/skill-issue-harness-engineering-for-coding-agents) - #### Too Many Tools Is Bad. We've seen this firsthand: plug too many MCP tools into your agent, and ...

21. [Harness Engineering: The Discipline of Building Systems That …](https://gtcode.com/articles/harness-engineering/) - Harness engineering is environment design for coding agents: constraints, documentation, feedback lo...

22. [Why Agent Harness Architecture is Important](https://contextua.dev/why-agent-harness-architecture-is-important/) - Two Families of Harness Design. An analysis of five top agent harnesses (Claude Code, Codex, Gemini,...

23. [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents) - The Claude Agent SDK is a powerful, general-purpose agent harness adept at coding, as well as other ...

24. [How to Turn Claude Code into a Full Engineering Team (Agent Harnesses Explained)](https://www.youtube.com/watch?v=xmB2oHoEKes) - Are your AI coding agents failing when you give them massive tasks? The problem isn’t the model’s in...

25. [The Emerging "Harness Engineering" Playbook](https://www.ignorance.ai/p/the-emerging-harness-engineering) - The converging best practices for building with coding agents, from OpenAI to Stripe to OpenClaw.

26. [Learnings from building an agent harness that now keeps ... - Reddit](https://www.reddit.com/r/ClaudeCode/comments/1rgmm8m/learnings_from_building_an_agent_harness_that_now/) - Learnings from building an agent harness that now keeps agents improving code w/ few errors for days...

27. [Designing Open Harnesses for AI Models | Vivek Trivedy posted on ...](https://www.linkedin.com/posts/vivek-trivedy-433509134_harnesses-often-act-as-the-set-of-opinions-activity-7413961987396771840-HxnF) - ... 2026 is the year of open harnesses where everyone can hack on harness design to build the dream ...

