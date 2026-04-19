# Upryaga: Reasoning Harness Framework — Design Spec

## Purpose

A pip-installable Python library for building reasoning harnesses around Anthropic Claude. The harness runs a Propose-Critique-Refine-Verify loop over reasoning problems, with Reflexion-style memory that accumulates failure experiences across runs. Evaluated against existing benchmarks (GSM8K, MATH).

This is a personal research project — learn by building the foundational harness patterns, then layer self-improvement on top in future iterations.

## Core Loop

The central abstraction is a `Harness` that orchestrates a reasoning loop:

1. **Retrieve**: query Memory for similar past problems and their reflections
2. **Reason**: generate a solution attempt, conditioned on the problem + retrieved memories + any prior critiques from this run
3. **Critique**: evaluate the solution — is it satisfactory?
4. **Refine or Accept**: if the critique identifies issues and we haven't hit `max_iterations`, loop back to step 2 with the critique as additional context. Otherwise, emit the final answer.
5. **Verify**: compare the final answer against ground truth (during benchmarking)
6. **Reflect & Store**: on failure, the Harness makes a separate LLM call to generate a reflection (what went wrong, what to try differently) and stores the full experience in Memory. On success, stores the experience without a reflection.

The loop runs up to `max_iterations` times (default: 3). Each iteration enriches the context — the Reasoner sees the original problem, retrieved memories, and all prior critiques from this run.

## Component Interfaces

Each component is a Python Protocol. Implementations can be swapped without inheritance.

### Reasoner

```python
class Reasoner(Protocol):
    async def reason(self, problem: Problem, context: ReasoningContext) -> Solution: ...
```

The default `ClaudeReasoner` calls Claude with a system prompt designed for step-by-step mathematical reasoning. It can optionally use extended thinking for harder problems.

### Critic

```python
class Critic(Protocol):
    async def critique(self, problem: Problem, solution: Solution) -> Critique: ...
```

`Critique` contains:
- `is_satisfactory: bool` — should the loop stop?
- `feedback: str` — what's wrong and what to try differently
- `confidence: float` — 0.0 to 1.0, how confident the critic is

The default `ClaudeCritic` uses a separate LLM call. Can use a cheaper model (e.g., Haiku) to save cost.

### Memory

```python
class Memory(Protocol):
    async def retrieve(self, problem: Problem) -> list[Experience]: ...
    async def store(self, experience: Experience) -> None: ...
```

The default `ReflexionMemory` implementation:
- Stores experiences as JSON files on disk (one file per benchmark run)
- Retrieves similar past problems using TF-IDF text similarity
- Prioritizes failures with reflections over successes
- Returns top-k most relevant experiences (default k=3)

### Verifier

```python
class Verifier(Protocol):
    def verify(self, solution: Solution, ground_truth: Any) -> VerificationResult: ...
```

Deterministic — no LLM call. Parses the answer from model output, compares to ground truth. `VerificationResult` contains `correct: bool` and `parsed_answer`.

For math benchmarks: parse the final numeric answer, handle equivalences (1/2 == 0.5).

## Data Types

All data types use Pydantic models:

- **Problem**: `question: str`, `metadata: dict` (domain, difficulty, ground_truth, dataset source)
- **Solution**: `answer: str`, `reasoning: str` (the model's chain of thought), `thinking: str | None` (extended thinking trace if used)
- **ReasoningContext**: `memories: list[Experience]`, `prior_critiques: list[Critique]`
- **Experience**: `problem: Problem`, `solution: Solution`, `correct: bool`, `iterations: int`, `reflection: str | None`
- **Critique**: `is_satisfactory: bool`, `feedback: str`, `confidence: float`
- **VerificationResult**: `correct: bool`, `parsed_answer: Any`

## Model Layer

```python
class ClaudeModel:
    def __init__(self, model: str = "claude-sonnet-4-6", max_tokens: int = 4096): ...

    async def generate(self, messages, system=None, temperature=1.0) -> ModelResponse: ...

    async def generate_with_thinking(self, messages, system=None, budget_tokens=8192) -> ModelResponse: ...
```

- Thin wrapper around `anthropic.AsyncAnthropic()`
- Tracks cumulative token usage (input, output, cache tokens)
- Extended thinking support via `generate_with_thinking`
- No provider abstraction — Claude only

`ModelResponse` contains: `content: str`, `thinking: str | None`, `usage: TokenUsage`.

## Benchmark Runner

```python
runner = BenchmarkRunner(harness=my_harness)

results = await runner.run(
    dataset="gsm8k",
    split="test",
    limit=100,
)

print(results.summary())
# Accuracy: 82/100 (82.0%)
# Avg iterations: 2.3
# Avg tokens/problem: 4,120
# Total cost: $1.47
```

Built-in dataset support:
- **GSM8K**: grade school math, 8.5K problems. Answer is final number.
- **MATH**: competition math. Harder problems, symbolic answer equivalence.

Both loaded via HuggingFace `datasets` library (downloads and caches automatically).

The runner:
- Iterates through problems sequentially
- Runs the harness on each problem
- Collects per-problem results (correct/incorrect, iterations used, tokens, full reasoning trace)
- Saves complete results to JSON
- Reports summary metrics: accuracy, avg iterations, avg tokens, total cost
- Supports `limit` parameter for quick iteration during development

## Project Setup

Follows the same setup as the `lythonic` project (simple-modern-uv template):

- **Build system**: hatchling + uv-dynamic-versioning (version from git tags)
- **Package manager**: uv (never use pip or python directly)
- **Linting**: ruff (check + format) + basedpyright + codespell, via `devtools/lint.py`
- **Testing**: pytest + pytest-asyncio + pytest-cov
- **CI**: GitHub Actions — matrix test on Python 3.11-3.13 across ubuntu/macos/windows
- **Publishing**: PyPI via trusted publishing on GitHub release
- **Python version**: 3.11+ (use modern Python: type annotations, generics, `from __future__ import annotations`)
- **GitHub repo**: `walnutgeek/upryaga`

### Project Structure

```
upryaga/
├── pyproject.toml
├── Makefile                        # install, lint, test, build shortcuts
├── .python-version                 # 3.11
├── .gitignore
├── devtools/
│   └── lint.py                     # codespell + ruff + basedpyright
├── .github/
│   └── workflows/
│       ├── ci.yml                  # matrix CI
│       └── publish.yml             # PyPI publish on release
├── .claude/
│   └── skills/
│       └── do_release/
│           └── SKILL.md            # release preparation skill
├── src/
│   └── upryaga/
│       ├── __init__.py
│       ├── harness.py              # Harness class — the main loop
│       ├── components/
│       │   ├── __init__.py
│       │   ├── protocols.py        # Protocol definitions
│       │   ├── reasoner.py         # ClaudeReasoner
│       │   ├── critic.py           # ClaudeCritic
│       │   ├── memory.py           # ReflexionMemory
│       │   └── verifier.py         # MathVerifier
│       ├── model.py                # ClaudeModel wrapper
│       └── benchmark/
│           ├── __init__.py
│           ├── runner.py           # BenchmarkRunner
│           ├── datasets.py         # Dataset loaders
│           └── metrics.py          # Accuracy, tokens, cost
├── tests/
├── examples/
│   └── gsm8k_reflexion.py          # End-to-end example
└── docs/
```

## Dependencies

- `anthropic` — Claude API client
- `pydantic` — data models
- `datasets` — HuggingFace dataset loading (for benchmarks)
- `scikit-learn` — TF-IDF similarity for memory retrieval

Dev dependencies: `pytest`, `pytest-sugar`, `pytest-asyncio`, `pytest-cov`, `ruff`, `basedpyright`, `codespell`, `rich`, `funlog`, `coverage`.

## Usage Example

```python
from upryaga import Harness
from upryaga.components import ClaudeReasoner, ClaudeCritic, ReflexionMemory
from upryaga.benchmark import BenchmarkRunner

harness = Harness(
    reasoner=ClaudeReasoner(model="claude-sonnet-4-6"),
    critic=ClaudeCritic(model="claude-haiku-4-5-20251001"),
    memory=ReflexionMemory(path="./memory"),
    max_iterations=3,
)

# Run on a single problem
solution = await harness.solve(Problem(question="What is 247 × 83?"))

# Benchmark
runner = BenchmarkRunner(harness)
results = await runner.run("gsm8k", limit=50)
print(results.summary())
```

## What This Design Does NOT Include (Future Work)

- Multi-provider model support — Claude only for now
- Q-value learning on memories (MemRL-style) — future layer
- Self-improvement of harness configuration (Meta-Harness/ADAS-style) — future layer
- Parallel problem execution — sequential for simplicity
- Vector database for memory — file-based TF-IDF for now
- Web UI or visualization — CLI and JSON output only
