---
name: skill-optimizer
description: >
  Optimize any Claude Code skill using DSPy GEPA with real execution scoring.
  Generates candidate SKILL.md variants, tests each on real tasks, scores
  output quality with LLM judge, and selects the best. Use when the user asks
  to "optimize skill X", "improve skill X", or "tune skill X".
---

# Skill Optimizer

Optimizes a Claude Code skill by running GEPA (Grounded Evolutionary Prompt Adaptation) with a real execution metric. Each candidate SKILL.md is tested on actual tasks, the agent's output is scored by an LLM judge, and GEPA uses the scores + feedback to generate better variants.

## Prerequisites

1. Python venv with `dspy`, `mlflow`, `pyyaml`, `python-dotenv` installed
2. Vertex AI credentials configured (`ANTHROPIC_VERTEX_PROJECT_ID` env var set, `gcloud auth` active)
3. The target skill must have:
   - `SKILL.md` in its skill directory
   - `evals.json` with test cases (or use `--generate-evals`)
4. MLflow server running (optional, for logging results)

## Workflow

### Step 1: Verify Config

All optimizer settings are in `<SKILL_DIR>/config.yaml` (this skill's directory, not the target skill). Key sections to review:

```yaml
# Which model and Vertex AI project to use
skillopt:
  model: "vertex_ai/claude-opus-4-6"
  vertex_project: "your-gcp-project-id"
  vertex_location: "global"
  max_evals: 3

# Quality dimensions — what the LLM judge scores on agent output
quality_dimensions:
  task_completion:
    weight: 3.0
    definition: "Did the agent fully complete the assigned task?"
  correctness:
    weight: 3.0
    definition: "Is the output correct? Are conclusions supported by evidence?"
  # ... add/modify dimensions for your skill

# Task suite — test cases the skill will be run on
task_suite:
  - name: "test-case-1"
    prompt: "Your task prompt here"

# Scoring weights
scoring:
  quality_weight: 0.75    # LLM-judged output quality
  static_weight: 0.25     # skill file quality (conciseness, structure)
```

Ensure `task_suite` has diverse test cases that cover different aspects of the skill. More variety = less overfitting.

**Dry run first** — validate config and evals without running the full optimization:

```bash
source <PROJECT_DIR>/.venv/bin/activate
python3 <SKILL_DIR>/scripts/optimize.py \
  <TARGET_SKILL_DIR> \
  --evals <TARGET_SKILL_DIR>/evals.json \
  --config <SKILL_DIR>/config.yaml \
  --project-root <PROJECT_DIR> \
  --dry-run
```

### Step 2: Run the Optimizer

```bash
source <PROJECT_DIR>/.venv/bin/activate
python3 <SKILL_DIR>/scripts/optimize.py \
  <TARGET_SKILL_DIR> \
  --evals <TARGET_SKILL_DIR>/evals.json \
  --config <SKILL_DIR>/config.yaml \
  --project-root <PROJECT_DIR> \
  -o /tmp/skill-optimizer/output
```

The model and Vertex AI credentials are read from `config.yaml` (`skillopt.model`, `skillopt.vertex_project`, `skillopt.vertex_location`). No environment variable overrides needed.

This runs ~60 minutes (3 evals × ~20 min each). Each eval:
1. GEPA generates a candidate SKILL.md
2. `run_parallel.py` runs it on all tasks in the task suite concurrently (up to 6 parallel `claude -p` processes)
3. LLM judge scores each agent output on quality dimensions
4. Static analysis scores the skill file (conciseness, structure)
5. Overfitting penalty applied for task-specific terms
6. Score + rich feedback returned to GEPA for reflection

**If a trial hangs:** The `trial_timeout` in config (default 1800s) controls per-trial timeout. If the optimizer appears stuck, check `/tmp/skill-optimizer/trials/` for completed trials. Kill and restart with fewer tasks in `task_suite` or a lower timeout if needed.

### Step 3: Review Output

The output is at the path specified by `-o`:
- `SKILL.md` — the optimized variant
- `benchmark.json` — scores and metadata

Check for:
- **Score improvement** over baseline
- **Reference preservation** — does it still reference external files?
- **Overfitting** — does it contain task-specific terms?
- **Conciseness** — is it shorter or longer than the original?

```bash
wc -l <OUTPUT_DIR>/SKILL.md
grep -c "references/\|templates/\|scripts/" <OUTPUT_DIR>/SKILL.md
```

### Step 4: Save to MLflow (Optional)

```bash
python3 << 'PYEOF'
import mlflow, yaml, json
from datetime import datetime
config = yaml.safe_load(open("<SKILL_DIR>/config.yaml"))
mlflow.set_tracking_uri(config["tracking_uri"])
mlflow.set_experiment(config["optimizer_experiment"])
benchmark = json.load(open("<OUTPUT_DIR>/benchmark.json"))
skill_name = benchmark["metadata"]["skill_name"]
run_name = f"gepa-{skill_name}-{datetime.now().strftime('%Y%m%d-%H%M')}"
with mlflow.start_run(run_name=run_name) as run:
    mlflow.log_artifact("<OUTPUT_DIR>/SKILL.md", "skill-variant")
    mlflow.log_artifact("<OUTPUT_DIR>/benchmark.json", "skill-variant")
    mlflow.log_metric("static_score", benchmark["scores"]["static_analysis"])
    mlflow.log_metric("reduction_pct", benchmark["metrics"]["reduction_percent"])
    mlflow.set_tag("model", benchmark["metadata"]["model"])
    mlflow.set_tag("max_evals", benchmark["metadata"]["max_evals"])
    print(f"Saved: {run.info.run_id}")
PYEOF
```

## How It Works

### Scoring Architecture

```
Final score = (quality_weight × agent-eval) + (static_weight × static) - overfit_penalty

Agent-eval (LLM judge):
  For each task in task_suite:
    1. Swap candidate SKILL.md into skill directory
    2. Run Claude agent on the task (via run_parallel.py)
    3. LLM judge reads agent output + task prompt
    4. Scores each quality dimension (1.0-5.0)
    5. Weighted composite across all dimensions

Static analysis:
  - Filler phrase removal
  - Conciseness (character reduction)
  - Code block preservation
  - Structure (frontmatter, sections)

Overfit penalty:
  - Auto-extracts CamelCase identifiers from task prompts
  - Penalizes -1% per task-specific term found in skill (max -15%)
  - Forces GEPA to generalize instead of memorize
```

### GEPA Loop

```
Eval 1: Rewrite SKILL.md → run tasks → score 0.845
  GEPA reflects: "correctness low on task 3, missing error handling guidance"
  
Eval 2: Mutated rewrite → run tasks → score 0.869
  GEPA reflects: "improved, but communication could be better"

Eval 3: Final mutation → run tasks → score 0.874
  Best variant selected and output
```

GEPA returns `ScoreWithFeedback` — not just a number, but per-task breakdowns, weak dimensions, and overfitting warnings. The reflector uses this to make targeted improvements.

### Reference File Handling

The optimizer reads `references/*.md`, `templates/*.md`, and `scripts/*.sh` from the target skill directory and passes them as read-only context to the rewriter. The rewriter instruction says:

> "The skill references external files. Keep these references — do NOT inline their content."

This prevents the optimizer from absorbing reference knowledge into the SKILL.md.

## Config Reference

### skillopt

- `model` — DSPy model string (e.g. `vertex_ai/claude-opus-4-6`)
- `vertex_project` — GCP project ID for Vertex AI
- `vertex_location` — Vertex AI region (e.g. `global`)
- `max_evals` — number of GEPA iterations (default 3)
- `evals_path` — path to evals.json relative to project root

### quality_dimensions

Each dimension needs:
- `weight` — relative importance (higher = more impact on composite)
- `definition` — shown to the LLM judge (domain-specific guidance)
- `fixed` (optional) — if set, dimension is hardcoded to this value (not LLM-scored)

### task_suite

Each task needs:
- `name` — identifier
- `prompt` — the exact prompt sent to `claude -p`

### scoring

- `quality_weight` — fraction for LLM-judged quality (default 0.75)
- `static_weight` — fraction for static analysis (default 0.25)
- `overfit_penalty_per_term` — penalty per task-specific term (default 0.01)
- `overfit_penalty_max` — maximum total penalty (default 0.15)

### overfit_terms (optional)

Explicit list of terms to penalize. If not provided, auto-extracted from task suite prompts using CamelCase pattern matching.

### optimization

- `trial_timeout` — max seconds per trial before killing (default 1800)

## Rules

- **Real execution only.** Every score comes from running the skill on actual tasks.
- **No overfitting.** The overfit penalty ensures general patterns, not memorized answers.
- **Preserve references.** External files are context, not content to inline.
- **Config-driven.** Model, dimensions, tasks, and scoring weights are all in config.yaml.
- **Self-contained.** No external skill dependencies — everything is in this skill's directory.
