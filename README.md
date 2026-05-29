# SkillOpt

Optimize Claude Code agent skills using [GEPA](https://github.com/gepa-ai/gepa) (Greedy Evolutionary Prompt Adaptation) with real execution scoring.

Each candidate SKILL.md is tested on actual tasks via `claude -p`, OTEL traces are scored by a GPT-4o judge against expected findings, and GEPA's Pareto frontier selects improvements that don't regress other tasks.

## Setup

```bash
pip install -r requirements.txt
```

**Required credentials:**
- Vertex AI: `gcloud auth application-default login` (for GEPA reflection LM)
- OpenAI: `export OPENAI_API_KEY=...` (for GPT-4o judge)
- Claude CLI installed and authenticated

## Usage

```bash
# Start MLflow
mlflow server --host 0.0.0.0 --port 5000 &

# Dry run — validate config and evals
python scripts/optimize.py <target-skill-dir> \
  --config config.yaml \
  --project-root <project-root> \
  --model vertex_ai/claude-opus-4-6 \
  --dry-run

# Full optimization
python scripts/optimize.py <target-skill-dir> \
  --evals <target-skill-dir>/evals.json \
  --config config.yaml \
  --project-root <project-root> \
  --model vertex_ai/claude-opus-4-6 \
  --max-evals 6
```

Output saved to `<target-skill-dir>_Optimized/` with `SKILL.md` and `benchmark.json`.

## How It Works

```
GEPA select task → reflect on feedback → mutate SKILL.md → run claude -p trials
→ match OTEL traces by trial_id → GPT-4o judge scores → Pareto accept/reject
```

**Per iteration:**
1. GEPA picks a train task (minibatch=1, epoch-shuffled)
2. Runs N=2 trials, scores traces, builds CRITICAL/WEAK/OK feedback per dimension
3. Claude Opus (reflection LM) reads feedback + reference files, proposes targeted edits
4. Runs N=2 trials with mutant on same task — accept if better
5. If accepted, runs N=3 trials on held-out test tasks for validation
6. Pareto frontier keeps the mutant only if it improves without regressing

### Scoring

```
quality   = Σ(dim_score × weight) / (total_weight × 5.0)   # from traces via GPT-4o
static    = conciseness + reduction + code_preserved        # from SKILL.md text
overfit   = min(0.15, count(task_specific_terms) × 0.01)    # anti-memorization
blended   = 0.75 × quality + 0.25 × static - overfit       # final (0.0–1.0)
```

### Trace-Based Judging

GPT-4o reads 32K chars of OTEL trace spans (tool calls, outputs, reasoning) — the full investigation, not just the final report. Each trace matched by `custom.trial_id` set in `start-traced.sh`.

### Pareto Frontier

Multiple candidates kept — each best on different tasks. Mutants accepted only if they push the frontier forward without being worse on all tasks.

## Project Structure

```
config.yaml              # All configuration
requirements.txt         # Python dependencies
scripts/
  optimize.py            # Main optimizer — SkillOptimizerAdapter + GEPA + scoring
  run_parallel.py        # Parallel trial runner — spawns N claude -p processes
  start-traced.sh        # OTEL tracing wrapper — sets custom.trial_id
```

## Configuration

Edit `config.yaml`:

```yaml
runner:
  command: "claude -p"           # agent CLI
  skill_dir: ".claude/skills"    # where skills live

optimization:
  trial_timeout: 1800            # 30 min per trial
  runs_per_task: 3               # N runs for statistics

skillopt:
  model: "vertex_ai/claude-opus-4-6"
  max_iterations: 6               # GEPA reflect-mutate-check cycles
  reflection_minibatch_size: 1   # train tasks per batch

scoring:
  quality_weight: 0.75
  static_weight: 0.25

judge:
  model: "openai/gpt-4o"
  agent_output_max_chars: 32000  # trace context window

quality_dimensions:
  task_completion: { weight: 3.0, definition: "..." }
  correctness: { weight: 3.0, definition: "..." }
  # ...

task_suite:
  - name: "task-1"
    prompt: "Your task prompt"
    split: train
  - name: "task-2"
    prompt: "Held-out task"
    split: test
```

## evals.json

Each task needs expected findings for reference-based scoring:

```json
{
  "skill_name": "my-skill",
  "evals": [
    {
      "name": "task-1",
      "prompt": "...",
      "expected_findings": [
        "Root cause: X failed due to Y",
        "Remediation: do Z"
      ]
    }
  ]
}
```

## License

Apache-2.0
