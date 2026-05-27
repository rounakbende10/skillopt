# SkillOpt

Optimize Claude Code agent skills using [GEPA](https://github.com/gepa-ai/gepa) (Greedy Evolutionary Prompt Adaptation) with real execution scoring. Each candidate SKILL.md is tested on actual tasks via `claude -p`, traces are scored by a GPT-4o judge, and GEPA's Pareto frontier selects improvements.

## How It Works

```
GEPA reflect → mutate SKILL.md → run claude -p trials → OTEL traces → GPT-4o judge → Pareto accept/reject
```

1. **GEPA** picks a train task and reflects on structured feedback (CRITICAL/WEAK/OK per quality dimension)
2. **Claude Opus** (reflection LM) proposes a targeted mutation to SKILL.md
3. **`run_parallel.py`** spawns N parallel `claude -p` trials with the mutated skill installed
4. **`start-traced.sh`** wraps each trial with OTEL instrumentation, setting `custom.trial_id` for trace matching
5. **GPT-4o judge** reads 32K chars of OTEL trace spans and scores against expected findings
6. **Pareto frontier** accepts the mutant only if it improves without regressing other tasks

## Prerequisites

- Python 3.10+ with `gepa`, `dspy-ai`, `mlflow`, `openai`, `pyyaml` installed
- Vertex AI credentials configured (for GEPA reflection LM)
- `OPENAI_API_KEY` set (for GPT-4o judge)
- `claude` CLI installed (the agent under optimization)
- MLflow server running

## Quick Start

```bash
# 1. Activate venv
source .venv/bin/activate

# 2. Start MLflow
mlflow server --host 0.0.0.0 --port 5000 &

# 3. Run the optimizer
python scripts/optimize.py \
  <target-skill-dir> \
  --evals <target-skill-dir>/evals.json \
  --config config.yaml \
  --project-root <project-root>
```

## Project Structure

```
config.yaml              # All configuration — scoring, judge, GEPA, tasks
SKILL.md                 # Claude Code skill file (instructs Claude how to run the optimizer)
scripts/
  optimize.py            # Main optimizer — SkillOptimizerAdapter + GEPA integration + scoring
  run_parallel.py        # Parallel trial runner — spawns N claude -p processes
  start-traced.sh        # OTEL tracing wrapper — sets custom.trial_id for trace matching
```

## Configuration

All settings live in `config.yaml`:

```yaml
# Agent runner
runner:
  command: "claude -p"
  skill_dir: ".claude/skills"
  skill_file: "SKILL.md"

# GEPA parameters
skillopt:
  model: "vertex_ai/claude-opus-4-6"    # reflection LM
  max_evals: 6                           # GEPA iterations
  reflection_minibatch_size: 1           # train tasks per reflection batch

# Scoring formula: 0.75 × quality + 0.25 × static - overfit
scoring:
  quality_weight: 0.75
  static_weight: 0.25
  overfit_penalty_per_term: 0.01
  overfit_penalty_max: 0.15

# GPT-4o judge
judge:
  model: "openai/gpt-4o"
  agent_output_max_chars: 32000          # trace context window

# Quality dimensions scored by judge (1.0-5.0 each)
quality_dimensions:
  task_completion: { weight: 3.0 }
  correctness: { weight: 3.0 }
  reasoning_quality: { weight: 2.0 }
  tool_mastery: { weight: 1.5 }
  efficiency: { weight: 1.5 }
  # ...

# Task suite — train/test split
task_suite:
  - name: "task-1"
    prompt: "..."
    split: train
  - name: "task-2"
    prompt: "..."
    split: test
```

## Architecture

### SkillOptimizerAdapter

Implements GEPA's `GEPAAdapter` protocol with two methods:

- **`evaluate(batch, candidate)`** — installs candidate SKILL.md, runs `claude -p` trials via `run_parallel.py`, matches OTEL traces by `custom.trial_id`, scores with GPT-4o judge, returns `EvaluationBatch` with per-task scores
- **`make_reflective_dataset(candidate, eval_batch)`** — packages per-dimension scores as structured CRITICAL/WEAK/OK feedback for GEPA's reflection LM

### Scoring

```
quality   = Σ(dimension_score × weight) / (total_weight × 5.0)    # from traces via GPT-4o
static    = conciseness + reduction + code_preserved + structure   # from SKILL.md text
overfit   = min(0.15, count(dump_specific_terms) × 0.01)          # penalizes memorization
blended   = 0.75 × quality + 0.25 × static - overfit              # final score (0.0-1.0)
```

### Trace Matching

Each trial gets a unique `trial_id` passed via `start-traced.sh --trial-id <id>`. This sets `custom.trial_id` in `OTEL_RESOURCE_ATTRIBUTES`. After trials complete, `_match_traces_to_trials()` queries MLflow traces and matches by this attribute.

### Pareto Frontier

GEPA maintains multiple candidates on a Pareto frontier — each excelling on different tasks. A mutant is accepted only if it improves at least one task without being worse on all others. This prevents the optimizer from trading off one task's quality to improve another.

## evals.json Format

Each task needs expected findings for the judge to score against:

```json
{
  "skill_name": "my-skill",
  "evals": [
    {
      "name": "test-case-1",
      "prompt": "...",
      "expected_findings": [
        "Root cause: X component failed due to Y",
        "Remediation: do Z"
      ]
    }
  ]
}
```

## License

Apache-2.0
