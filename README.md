# SkillOpt

Optimize Claude Code agent skills using [GEPA](https://github.com/gepa-ai/gepa) (Greedy Evolutionary Prompt Adaptation) with real execution scoring.

Each candidate SKILL.md is tested on actual tasks via `claude -p`, OTEL traces are scored by an LLM judge against expected findings, and GEPA's Pareto frontier selects improvements that don't regress other tasks.

## Setup

```bash
pip install -r requirements.txt
```

**Required credentials:**
- Vertex AI: `gcloud auth application-default login` (for GEPA reflection LM)
- LLM judge API key (e.g., `export OPENAI_API_KEY=...` for OpenAI models)
- Claude CLI installed and authenticated
- Claude Code SessionEnd hook configured (`.claude/hooks/log-session-id.sh`)

## Usage

```bash
# Start MLflow
mlflow server --host 0.0.0.0 --port 5000 &

# Run optimization
python scripts/optimize.py <target-skill-dir> \
  --config config.yaml \
  --project-root <project-root>
```

Output saved to `<target-skill-dir>_Optimized/` with `SKILL.md` and `benchmark.json`.

## How It Works

```
GEPA select task → reflect on feedback → mutate SKILL.md → run claude -p trials
→ match OTEL traces by session_id → LLM judge scores → Pareto accept/reject
```

**Per iteration:**
1. GEPA picks a train task minibatch (epoch-shuffled)
2. Runs N trials, scores traces, builds CRITICAL/WEAK/OK feedback per dimension
3. Maps weak dimensions to relevant SKILL.md sections via keyword matching
4. Reflection LM reads feedback + section mapping + reference files, proposes targeted edits
5. Runs N trials with mutant on same tasks — accept if better
6. If accepted, runs on held-out test tasks for validation
7. Pareto frontier keeps the mutant only if it improves without regressing

### Scoring

```
quality   = Σ(dim_score × weight) / (total_weight × 5.0)   # from traces via LLM judge
static    = conciseness + reduction + code_preserved        # from SKILL.md text
overfit   = min(0.15, count(task_specific_terms) × 0.01)    # anti-memorization
blended   = 0.75 × quality + 0.25 × static - overfit       # final (0.0–1.0)
```

### Trace-Based Judging

The LLM judge (configurable via `judge.model`, any litellm-supported model) reads the full OTEL trace spans (tool calls, outputs, reasoning). Each trace matched by `session_id` written by a Claude Code SessionEnd hook. Failed/unscored trials are excluded from stats with specific skip reasons logged to MLflow.

### Pareto Frontier

Multiple candidates kept — each best on different tasks. Mutants accepted only if they push the frontier forward without being worse on all tasks.

## Project Structure

```
config.yaml              # All configuration (models, scoring, tasks, paths)
requirements.txt         # Python dependencies
scripts/
  optimize.py            # Main optimizer — SkillOptimizerAdapter + GEPA + scoring
  run_parallel.py        # Parallel trial runner — spawns N claude -p processes
  start-traced.sh        # OTEL tracing wrapper — exports TRIAL_ID for session matching
```

## Configuration

Edit `config.yaml`:

```yaml
runner:
  command: "claude -p"           # agent CLI
  skill_dir: ".claude/skills"    # where skills live

optimization:
  trial_timeout: 1800            # 30 min per trial
  runs_per_task: 2               # N runs for LCB scoring

skillopt:
  model: "vertex_ai/claude-opus-4-6"
  max_iterations: 3               # GEPA reflect-mutate-check cycles
  reflection_minibatch_size: 2   # train tasks per batch
  pass_traces_to_reflection: true # include trace conversations in reflection feedback

scoring:
  quality_weight: 0.75
  static_weight: 0.25

judge:
  model: "openai/gpt-4o"          # any litellm-supported model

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
