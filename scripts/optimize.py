#!/usr/bin/env python3
"""
Iterative Skill Optimization with Real Execution Metric

Optimizes AI agent skills through controlled iteration with reflection.
Each iteration: generate variant → run on train/test tasks × N → score
with LLM judge → accumulate train feedback → rewrite. Selects the variant
with best generalization (min of train and test scores).

Pipeline:
  Phase 1: Load evals and reference file context
  Phase 2: Iterative optimization — each iteration runs one variant on all tasks
  Phase 3: Output best variant with scores and benchmark

Usage:
    python optimize.py <skill_path> --evals <evals.json> \\
        --config <optimizer-config.yaml> --project-root <path>
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import dspy
from dotenv import load_dotenv

load_dotenv()


def _load_skill(skill_path: Path) -> tuple[str, str, int, list[str]]:
    """Load a skill directory. Returns (content, name, line_count, reference_files)."""
    skill_md = skill_path / "SKILL.md"
    if not skill_md.exists():
        raise FileNotFoundError(f"Missing SKILL.md in {skill_path}")
    content = skill_md.read_text(encoding="utf-8")
    name = skill_path.name
    lines = len(content.split("\n"))
    refs = sorted(skill_path.glob("references/*.md"))
    return content, name, lines, [str(r.name) for r in refs]


# ============================================================================
# Phase 1: Eval Loading & Reference Context
# ============================================================================

def load_evals(evals_path: Path) -> dict:
    with open(evals_path, "r", encoding="utf-8") as f:
        return json.load(f)


class GenerateEvalCases(dspy.Signature):
    """Generate evaluation test cases for a Claude Agent Skill."""
    skill_content: str = dspy.InputField(desc="The skill's SKILL.md content")
    skill_name: str = dspy.InputField(desc="Name of the skill")
    test_cases: str = dspy.OutputField(
        desc='JSON: {"evals": [{"id": 1, "name": "short-name", "prompt": "realistic user prompt", "expected_output": "description of success"}]}'
    )


class GenerateAssertions(dspy.Signature):
    """Generate verifiable assertions for a skill evaluation test case."""
    skill_content: str = dspy.InputField(desc="The SKILL.md content")
    eval_prompt: str = dspy.InputField(desc="The user's task prompt")
    expected_output: str = dspy.InputField(desc="Description of expected result")
    assertions: str = dspy.OutputField(
        desc='JSON array of 3-6 verifiable assertion strings'
    )


def generate_assertions_for_evals(evals_data: dict, skill_content: str, verbose: bool = False) -> dict:
    generator = dspy.ChainOfThought(GenerateAssertions)
    for eval_case in evals_data.get("evals", []):
        if eval_case.get("expectations"):
            continue
        if verbose:
            print(f"    Generating assertions for eval {eval_case.get('id')}...")
        result = generator(
            skill_content=skill_content[:6000],
            eval_prompt=eval_case["prompt"],
            expected_output=eval_case.get("expected_output", ""),
        )
        try:
            parsed = json.loads(result.assertions)
            eval_case["expectations"] = parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            eval_case["expectations"] = [
                l.strip().lstrip("-*").strip()
                for l in result.assertions.strip().split("\n")
                if l.strip() and len(l.strip()) > 10
            ]
    return evals_data


def auto_generate_evals(skill_content: str, skill_name: str, verbose: bool = False) -> dict:
    if verbose:
        print("  Generating eval test cases from skill content...")
    generator = dspy.ChainOfThought(GenerateEvalCases)
    result = generator(skill_content=skill_content[:6000], skill_name=skill_name)
    try:
        data = json.loads(result.test_cases)
        if "evals" not in data:
            data = {"evals": data if isinstance(data, list) else []}
        data["skill_name"] = skill_name
        return data
    except json.JSONDecodeError:
        return {"skill_name": skill_name, "evals": []}


def build_reference_context(skill_path: Path) -> str:
    """Read all reference, template, and script files as read-only context."""
    parts = []
    search_dirs = [
        ("references", "*.md"),
        ("templates", "*.md"),
    ]
    for subdir, pattern in search_dirs:
        d = skill_path / subdir
        if not d.exists():
            continue
        for f in sorted(d.glob(pattern)):
            try:
                content = f.read_text(encoding="utf-8")
                rel = f"{subdir}/{f.name}"
                parts.append(
                    f"## File: {rel} (READ-ONLY — reference this file in SKILL.md, do NOT inline its content)\n"
                    f"```\n{content}\n```"
                )
            except (UnicodeDecodeError, PermissionError):
                continue
    if not parts:
        return ""
    return "# Skill Reference Files\n\nThese files exist in the skill directory. " \
           "The optimized SKILL.md MUST preserve references to them (e.g., " \
           "'See references/analysis-patterns.md'). Do NOT inline their content.\n\n" + \
           "\n\n".join(parts)


def format_eval_cases(eval_cases: list[dict]) -> str:
    lines = []
    for ec in eval_cases:
        lines.append(f"## Test Case {ec.get('id', '?')}: {ec.get('name', 'unnamed')}")
        lines.append(f"Prompt: {ec['prompt']}")
        lines.append(f"Expected: {ec.get('expected_output', 'N/A')}")
        assertions = ec.get("expectations", [])
        if assertions:
            lines.append("Assertions:")
            for a in assertions:
                lines.append(f"  - {a}")
        lines.append("")
    return "\n".join(lines)


# ============================================================================
# DSPy Module for Skill Optimization (with reference context)
# ============================================================================

class OptimizeSkillWithEvals(dspy.Signature):
    """Optimize a Claude Agent Skill to be effective, concise, and satisfy all evaluation criteria.

    Given the original skill content, evaluation test cases, and reference file context,
    rewrite the skill so that:

    1. HANDLE ALL TEST CASES: The optimized skill must contain the knowledge,
       commands, workflows, and guidance needed for an agent to produce responses
       satisfying every assertion in every test case.

    2. BE CONCISE: Remove filler phrases and verbose explanations.

    3. PRESERVE STRUCTURE: Keep frontmatter, section headers, and code blocks.

    4. PRESERVE REFERENCES: The skill references external files (references/*.md,
       templates/*.md, scripts/*.sh). Keep these references — do NOT inline their
       content into the skill. The reference_context shows what these files contain
       so you understand what they provide, but the skill should reference them,
       not duplicate them.

    The output must be a complete, valid SKILL.md file starting with --- frontmatter.
    """
    original_skill: str = dspy.InputField(desc="Original SKILL.md content to optimize")
    eval_cases: str = dspy.InputField(
        desc="Evaluation test cases with prompts and assertions"
    )
    reference_context: str = dspy.InputField(
        desc="Read-only contents of reference files the skill must continue to reference"
    )
    optimized_skill: str = dspy.OutputField(
        desc="Complete optimized SKILL.md that preserves references to external files"
    )


class ReflectAndImproveSkill(dspy.Signature):
    """Improve a skill based on real execution feedback from previous iterations.

    You are given a skill that was tested on real tasks. The feedback shows:
    - Per-task scores and which tasks scored low
    - Per-dimension quality scores (what aspects were weak)
    - Specific feedback from an LLM judge on what the agent did well/poorly

    Analyze the feedback carefully. Make TARGETED improvements to address the
    specific weaknesses identified. Do NOT change parts that are working well.
    The goal is to improve generalization — the skill should work on UNSEEN tasks
    of the same type, not just the specific tasks it was tested on.

    The output must be a complete, valid SKILL.md file starting with --- frontmatter.
    """
    current_skill: str = dspy.InputField(desc="Current SKILL.md to improve")
    eval_cases: str = dspy.InputField(desc="Evaluation test cases the skill must handle")
    reference_context: str = dspy.InputField(desc="Read-only reference files")
    reflection_history: str = dspy.InputField(
        desc="Accumulated feedback from ALL previous iterations — scores, dimension breakdowns, "
             "and specific weaknesses identified by the LLM judge"
    )
    optimized_skill: str = dspy.OutputField(
        desc="Improved SKILL.md addressing the identified weaknesses"
    )


class IdentifySectionsToEdit(dspy.Signature):
    """Given a weak quality dimension and judge feedback, identify which section(s)
    of the skill need editing to improve that specific dimension.

    You are given the list of section headers from a SKILL.md file.
    Pick 1-2 sections whose content most directly affects the weak dimension.
    Do NOT pick sections that are already strong or unrelated.
    """
    section_headers: str = dspy.InputField(
        desc="Numbered list of ## section headers from the skill file"
    )
    weak_dimension: str = dspy.InputField(
        desc="The quality dimension that scored lowest (e.g. 'correctness', 'reasoning_quality')"
    )
    dimension_definition: str = dspy.InputField(
        desc="What this dimension measures"
    )
    judge_feedback: str = dspy.InputField(
        desc="Specific feedback from the LLM judge about what went wrong"
    )
    sections_to_edit: str = dspy.OutputField(
        desc='JSON list of section header strings to edit, max 2. Example: ["## Diagnostic Workflow", "## Report Structure"]'
    )


class EditSkillSection(dspy.Signature):
    """Edit ONE section of a skill to improve a specific weak quality dimension.

    Rules:
    - Make targeted, specific improvements — add missing steps, clarify ambiguous instructions,
      fix incorrect guidance
    - Keep the section header unchanged
    - Keep the same scope — don't add content that belongs in other sections
    - Preserve any references to external files (references/*.md, scripts/*.sh)
    - Be concrete: add specific commands, specific checks, specific output formats
    - The goal is to improve generalization — changes should help on UNSEEN tasks of the same type
    """
    section_header: str = dspy.InputField(desc="The ## header of this section")
    section_content: str = dspy.InputField(desc="Current content of this section")
    full_skill_outline: str = dspy.InputField(
        desc="Headers of ALL sections in the skill (so you know what's covered elsewhere)"
    )
    weak_dimension: str = dspy.InputField(
        desc="The quality dimension to improve (e.g. 'correctness')"
    )
    dimension_definition: str = dspy.InputField(desc="What this dimension measures")
    judge_feedback: str = dspy.InputField(
        desc="Specific judge feedback about what went wrong in this dimension"
    )
    reference_context: str = dspy.InputField(
        desc="Read-only reference files available to the skill"
    )
    improved_content: str = dspy.OutputField(
        desc="Improved section content — same header, targeted changes only"
    )


def _parse_skill_sections(skill_md: str) -> list[dict]:
    """Parse SKILL.md into sections by ## headers.

    Returns list of {"header": "## ...", "content": "..."} dicts.
    Content before the first ## header goes into a section with header="".
    """
    sections = []
    current = {"header": "", "content": []}
    for line in skill_md.split("\n"):
        if line.startswith("## ") and not line.startswith("### "):
            if current["header"] or current["content"]:
                sections.append({"header": current["header"],
                                 "content": "\n".join(current["content"])})
            current = {"header": line, "content": []}
        else:
            current["content"].append(line)
    if current["header"] or current["content"]:
        sections.append({"header": current["header"],
                         "content": "\n".join(current["content"])})
    return sections


def _reconstruct_skill(sections: list[dict]) -> str:
    """Reconstruct SKILL.md from parsed sections."""
    parts = []
    for s in sections:
        if s["header"]:
            parts.append(s["header"])
        parts.append(s["content"])
    return "\n".join(parts)


class SkillOptimizerModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.initial_optimize = dspy.ChainOfThought(OptimizeSkillWithEvals)
        self.identify_sections = dspy.ChainOfThought(IdentifySectionsToEdit)
        self.edit_section = dspy.ChainOfThought(EditSkillSection)

    def forward(self, original_skill: str, eval_cases: str, reference_context: str,
                reflection_history: str = "",
                weak_dimension: str = "", dimension_definition: str = "",
                judge_feedback: str = "") -> str:
        if not reflection_history:
            result = self.initial_optimize(
                original_skill=original_skill,
                eval_cases=eval_cases,
                reference_context=reference_context,
            )
            return result.optimized_skill

        if not weak_dimension:
            # No dimension info — fall back to full rewrite
            result = dspy.ChainOfThought(ReflectAndImproveSkill)(
                current_skill=original_skill,
                eval_cases=eval_cases,
                reference_context=reference_context,
                reflection_history=reflection_history,
            )
            return result.optimized_skill

        # Targeted section editing
        sections = _parse_skill_sections(original_skill)
        headers = [s["header"] for s in sections if s["header"]]
        headers_str = "\n".join(f"{i+1}. {h}" for i, h in enumerate(headers))
        outline_str = "\n".join(headers)

        # Step 1: Identify which sections to edit
        try:
            identify_result = self.identify_sections(
                section_headers=headers_str,
                weak_dimension=weak_dimension,
                dimension_definition=dimension_definition,
                judge_feedback=judge_feedback,
            )
            target_headers = json.loads(identify_result.sections_to_edit)
            if not isinstance(target_headers, list):
                target_headers = [target_headers]
            target_headers = target_headers[:2]
        except Exception:
            target_headers = headers[:1] if headers else []

        if not target_headers:
            return original_skill

        # Step 2: Edit each target section
        edited_count = 0
        for i, section in enumerate(sections):
            if section["header"] not in target_headers:
                continue
            try:
                edit_result = self.edit_section(
                    section_header=section["header"],
                    section_content=section["content"],
                    full_skill_outline=outline_str,
                    weak_dimension=weak_dimension,
                    dimension_definition=dimension_definition,
                    judge_feedback=judge_feedback,
                    reference_context=reference_context,
                )
                sections[i]["content"] = edit_result.improved_content
                edited_count += 1
            except Exception:
                continue

        if edited_count == 0:
            return original_skill

        return _reconstruct_skill(sections)


# ============================================================================
# Real Execution Metric
# ============================================================================


def _run_trials(
    candidate_skill_md: str,
    skill_name: str,
    skill_dir: Path,
    project_root: Path,
    config: dict,
    verbose: bool = True,
    eval_num: int = 0,
) -> list[dict]:
    """Swap SKILL.md, run all dumps in parallel, return trial results."""
    variant_id = f"gepa-iter{eval_num}-{uuid.uuid4().hex[:8]}"
    variant_dir = Path(f"/tmp/skill-optimizer/gepa-candidates/{variant_id}")
    variant_dir.mkdir(parents=True, exist_ok=True)
    runner_cfg = config.get("runner", {})
    skill_file = runner_cfg.get("skill_file", "SKILL.md")
    (variant_dir / skill_file).write_text(candidate_skill_md)

    tasks = config.get("task_suite", [])

    if verbose:
        print(f"    Running {len(tasks)} dumps for candidate {variant_id}...")

    run_parallel_path = Path(__file__).parent / "run_parallel.py"
    trial_timeout = int(config.get("optimization", {}).get("trial_timeout", 1800))

    import yaml as _yaml
    tmp_config_path = variant_dir / "run_config.yaml"
    with open(tmp_config_path, "w") as _f:
        _yaml.dump(config, _f, default_flow_style=False)

    env = os.environ.copy()
    runner_env = runner_cfg.get("env", {})
    if runner_env:
        env.update({k: str(v) for k, v in runner_env.items()})

    try:
        proc = subprocess.run(
            [sys.executable, str(run_parallel_path),
             skill_name, str(tmp_config_path), str(project_root), str(variant_dir)],
            capture_output=True, text=True,
            cwd=str(project_root), env=env,
            timeout=trial_timeout * len(tasks),
        )
        if verbose and proc.stdout:
            for line in proc.stdout.strip().split("\n")[-12:]:
                print(f"      {line}")
    except subprocess.TimeoutExpired:
        if verbose:
            print(f"    Trials timed out")
    except Exception as e:
        if verbose:
            print(f"    Trial error: {e}")

    # Read trial results from the trials directory
    variant_name = variant_dir.name
    trials_dir = Path(config["paths"]["trials_dir"])
    runs_per_task = int(config.get("optimization", {}).get("runs_per_task", 1))
    max_retries = int(config.get("optimization", {}).get("max_retries", 2))
    results = []
    for task in tasks:
        for run_idx in range(runs_per_task):
            suffix = f"-r{run_idx}" if runs_per_task > 1 else ""
            trial_id = f"{variant_name}-{task['name']}{suffix}"
            trial_dir = trials_dir / trial_id
            info_path = trial_dir / "trial_info.json"
            if info_path.exists():
                import json as _json
                info = _json.load(open(info_path))
                results.append({
                    "trial_id": trial_id,
                    "task_name": task["name"],
                    "run_name": info.get("run_name", f"opt-{trial_id}"),
                    "status": info.get("status", "failed"),
                    "wall_clock_s": info.get("wall_clock_s", 0),
                    "stdout_path": str(trial_dir / "stdout.txt"),
                })
            else:
                results.append({
                    "trial_id": trial_id,
                    "task_name": task["name"],
                    "status": "failed",
                    "wall_clock_s": 0,
                    "stdout_path": "",
                })

    # Retry failed trials individually (sequential to avoid omc race condition)
    failed = [(i, r) for i, r in enumerate(results)
              if r["status"] != "completed" or not Path(r.get("stdout_path", "")).exists()
              or (Path(r.get("stdout_path", "")).exists() and not Path(r["stdout_path"]).read_text().strip())]
    if failed and max_retries > 0:
        task_by_name = {t["name"]: t for t in tasks}
        runner_command = runner_cfg.get("command", "claude -p")
        cmd_parts = runner_command.split()
        tracking_uri = config.get("tracking_uri", "")
        experiment_name = config.get("optimizer_experiment", "skill-optimizer")
        tracing_scripts = str(project_root / config["paths"]["mlflow_tracing_scripts"])
        use_tracing = tracking_uri and not tracking_uri.startswith("sqlite:")

        for retry_num in range(1, max_retries + 1):
            still_failed = []
            for idx, trial in failed:
                task_name = trial["task_name"]
                task = task_by_name.get(task_name)
                if not task:
                    continue
                retry_id = f"{trial['trial_id']}-retry{retry_num}"
                if verbose:
                    print(f"      Retrying {task_name} (attempt {retry_num})...")

                retry_dir = trials_dir / retry_id
                retry_dir.mkdir(parents=True, exist_ok=True)
                run_name = f"opt-{retry_id}"

                try:
                    if use_tracing:
                        start_script = str(Path(tracing_scripts) / "start-traced.sh")
                        agent_base_cmd = " ".join(cmd_parts)
                        cmd = [start_script, "--user", "skill-optimizer",
                               "--mlflow-url", tracking_uri,
                               "--experiment-name", experiment_name,
                               "--run-name", run_name,
                               "--trial-id", retry_id,
                               "--command", agent_base_cmd, "--", task["prompt"]]
                    else:
                        cmd = cmd_parts + [task["prompt"]]

                    result = subprocess.run(cmd, capture_output=True, text=True,
                                            cwd=str(project_root), env=env,
                                            timeout=trial_timeout)
                    stdout = result.stdout or ""
                    status = "completed" if result.returncode == 0 else "failed"
                except subprocess.TimeoutExpired as e:
                    stdout = (e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")) if e.stdout else ""
                    status = "timeout"
                except Exception:
                    stdout = ""
                    status = "failed"

                if stdout.strip():
                    (retry_dir / "stdout.txt").write_text(stdout)

                if status == "completed" and stdout.strip():
                    results[idx] = {
                        "trial_id": retry_id,
                        "task_name": task_name,
                        "run_name": run_name,
                        "status": status,
                        "wall_clock_s": 0,
                        "stdout_path": str(retry_dir / "stdout.txt"),
                    }
                    if verbose:
                        print(f"      Retry {task_name}: OK")
                else:
                    still_failed.append((idx, results[idx]))
                    if verbose:
                        print(f"      Retry {task_name}: {status}")

            failed = still_failed
            if not failed:
                break

        if verbose and failed:
            print(f"      {len(failed)} trial(s) still failed after {max_retries} retries")

    return results



def _build_dimension_definitions(weights: dict, ae_config: dict = None) -> str:
    """Build dimension definitions string from config."""
    if ae_config and "quality_dimensions" in ae_config:
        lines = []
        for dim, data in ae_config["quality_dimensions"].items():
            if data.get("fixed"):
                continue  # skip fixed dimensions — LLM doesn't score these
            defn = data.get("definition", f"Score for {dim}")
            weight = data.get("weight", 1.0)
            lines.append(f"- {dim} (weight {weight}): {defn}")
        return "\n".join(lines)

    # Fallback: generic definitions
    defaults = {
        "task_completion": "Did the agent fully complete the assigned task?",
        "correctness": "Is the output actually correct? Are conclusions supported by evidence?",
        "reasoning_quality": "Was the problem-solving approach logical and evidence-based?",
        "tool_mastery": "Were tools used appropriately and efficiently?",
        "efficiency": "Was the investigation focused without redundant or unnecessary steps?",
        "communication": "Is the output well-structured, clear, and actionable?",
    }
    lines = []
    for dim in weights:
        if dim in ("safety", "autonomy"):
            continue
        defn = defaults.get(dim, f"Score for {dim}")
        lines.append(f"- {dim} (weight {weights.get(dim, 1.0)}): {defn}")
    return "\n".join(lines)


def _get_llm_scored_dimensions(weights: dict, ae_config: dict = None) -> list[str]:
    """Get the list of dimensions the LLM should score (exclude fixed ones)."""
    if ae_config and "quality_dimensions" in ae_config:
        return [dim for dim, data in ae_config["quality_dimensions"].items()
                if not data.get("fixed")]
    fixed = {"safety", "autonomy"}
    return [d for d in weights if d not in fixed]


_used_trace_ids = set()


def _match_traces_to_trials(
    trial_results: list[dict],
    task_prompts: dict[str, str],
    tracking_uri: str,
    experiment_name: str,
    verbose: bool = True,
) -> dict[str, "mlflow.entities.Trace"]:
    """Match MLflow OTEL traces to trial results by user_prompt content.

    Returns dict mapping trial_id -> Trace object. Uses _used_trace_ids
    to prevent duplicate matching across runs.
    """
    import mlflow
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(experiment_name)
    if not exp:
        return {}

    try:
        all_traces = client.search_traces(
            experiment_ids=[exp.experiment_id],
            max_results=100,
            order_by=["timestamp DESC"],
        )
    except Exception as e:
        print(f"    trace search error: {e}", file=sys.stderr)
        return {}

    # Build trial_id → trace lookup from OTEL resource attributes
    trace_by_trial_id = {}
    for t in all_traces:
        if t.info.request_id in _used_trace_ids:
            continue
        if not t.data.spans:
            continue
        first_span = t.data.spans[0]
        attrs = getattr(first_span, "attributes", {}) or {}
        trace_trial_id = attrs.get("custom.trial_id", "")
        if trace_trial_id:
            trace_by_trial_id[trace_trial_id] = t

    matched = {}
    for trial in trial_results:
        if trial.get("status") != "completed":
            continue
        tid = trial.get("trial_id", "")
        task_name = trial.get("task_name", "")

        # Primary: match by trial_id attribute
        if tid and tid in trace_by_trial_id:
            matched[tid] = trace_by_trial_id[tid]
            _used_trace_ids.add(trace_by_trial_id[tid].info.request_id)
            if verbose:
                print(f"    matched {task_name} -> trace by trial_id {tid[:20]}... "
                      f"spans={len(trace_by_trial_id[tid].data.spans)}", file=sys.stderr)
            continue

        # Fallback: match by prompt content (for traces without trial_id)
        prompt = task_prompts.get(task_name, "")
        if not prompt:
            continue
        prompt_fragment = prompt[:80]
        for t in all_traces:
            if t.info.request_id in _used_trace_ids:
                continue
            if not t.data.spans:
                continue
            first_span = t.data.spans[0]
            attrs = getattr(first_span, "attributes", {}) or {}
            trace_prompt = attrs.get("user_prompt", "")
            if trace_prompt and prompt_fragment in trace_prompt:
                matched[tid] = t
                _used_trace_ids.add(t.info.request_id)
                if verbose:
                    print(f"    matched {task_name} -> trace by prompt {attrs.get('session.id', '')[:12]}... "
                          f"spans={len(t.data.spans)}", file=sys.stderr)
                break

    return matched


def _evaluate_traces(
    traces: list,
    task_prompts: dict[str, str],
    dimension_defs: str,
    scored_dims: list[str],
    judge_config: dict = None,
    tracking_uri: str = "",
    verbose: bool = True,
    expected_findings: dict[str, list[str]] = None,
) -> dict[str, dict]:
    """Score traces directly using openai judge on trace span events.

    Each trace is scored in-place: conversation extracted from spans (including
    tool.output events), then scored by GPT-4o against quality dimensions and
    expected findings (if provided).

    Returns dict mapping trace request_id -> {dim: score, "_justification": str, "_metrics": dict}.
    """
    import mlflow
    from mlflow.genai.scorers import scorer as mlflow_scorer
    from mlflow.entities import Feedback

    mlflow.set_tracking_uri(tracking_uri)

    jcfg = judge_config or {}
    prompt_max = jcfg.get("task_prompt_max_chars", 500)
    output_max = jcfg.get("agent_output_max_chars", 0)  # 0 = no truncation
    judge_model_raw = jcfg.get("model", "openai/gpt-4o")

    # Use openai client directly to avoid Vertex AI CLOSE_WAIT connection pool poisoning
    import openai
    openai_model = judge_model_raw.replace("openai/", "")
    oai_client = openai.OpenAI(timeout=300.0)

    # Shared dict: scorer writes per-trace results here
    trace_results = {}

    @mlflow_scorer
    def quality_judge(inputs, outputs, trace):
        rid = trace.info.request_id

        # Extract conversation + metrics from trace span events (in-place, no code-side extraction)
        conversation_parts = []
        metrics = {"tool_calls": 0, "llm_requests": 0, "total_tokens": 0,
                   "cache_read_tokens": 0, "cache_creation_tokens": 0,
                   "input_tokens": 0, "output_tokens": 0}

        for span in trace.data.spans:
            attrs = getattr(span, "attributes", {}) or {}
            span_type = attrs.get("span.type", "")

            if span_type == "interaction":
                prompt = attrs.get("user_prompt", "")
                if prompt:
                    conversation_parts.append(f"## User Turn\nPrompt: {prompt}\n")
            elif span_type == "llm_request":
                metrics["llm_requests"] += 1
                inp = int(attrs.get("input_tokens", 0) or 0)
                out = int(attrs.get("output_tokens", 0) or 0)
                cr = int(attrs.get("cache_read_tokens", 0) or 0)
                cc = int(attrs.get("cache_creation_tokens", 0) or 0)
                metrics["input_tokens"] += inp
                metrics["output_tokens"] += out
                metrics["cache_read_tokens"] += cr
                metrics["cache_creation_tokens"] += cc
                metrics["total_tokens"] += inp + out + cr + cc
                model = attrs.get("model", "")
                resp = attrs.get("llm_response", "") or attrs.get("gen_ai.completion", "")
                if resp:
                    conversation_parts.append(f"[LLM call: {model}]\n{resp[:2000]}\n")
            elif span_type == "tool":
                metrics["tool_calls"] += 1
                tool = attrs.get("tool_name", span.name)
                cmd = attrs.get("full_command", "")
                conversation_parts.append(f"### Tool: {tool}\n")
                if cmd:
                    conversation_parts.append(f"Command: `{cmd[:500]}`\n")
                otel_span = getattr(span, "_span", None)
                if otel_span and otel_span.events:
                    for ev in otel_span.events:
                        if ev.name == "tool.output" and ev.attributes:
                            output = ev.attributes.get("output", "")
                            if output:
                                conversation_parts.append(f"Output:\n{str(output)[:2000]}\n")

        conversation = "\n".join(conversation_parts)
        if not conversation or len(conversation) < 500:
            trace_results[rid] = {"_metrics": metrics, "_error": "no_conversation"}
            return [Feedback(name=d, value=1.0, rationale="No conversation extracted")
                    for d in scored_dims]

        # Resolve task prompt from trace
        first_attrs = getattr(trace.data.spans[0], "attributes", {}) or {}
        user_prompt = first_attrs.get("user_prompt", "")
        task_prompt = user_prompt
        for tp in task_prompts.values():
            if user_prompt and user_prompt[:80] in tp:
                task_prompt = tp
                break

        # Build expected findings section for this task
        findings_section = ""
        if expected_findings:
            for task_name, findings in expected_findings.items():
                if task_prompt and task_name.replace("-", " ") in task_prompt.lower().replace("-", " "):
                    findings_section = (
                        "\n\nEXPECTED FINDINGS (ground truth — score task_completion and correctness against these):\n"
                        + "\n".join(f"- {f}" for f in findings)
                    )
                    break

        dims_json = ", ".join(f'"{d}": <1.0-5.0>' for d in scored_dims)
        judge_prompt = (
            f"You are evaluating an AI agent's diagnostic investigation from its execution trace. "
            f"Score BOTH the findings (did it identify the right root cause?) AND the process "
            f"(was the investigation efficient, logical, and well-structured?).\n\n"
            f"Score each dimension 1.0-5.0 (use decimals like 3.5, 4.2). Use the full range.\n\n"
            f"Scoring guide:\n"
            f"- 1.0 = completely wrong or missing\n"
            f"- 2.0 = partially attempted, major gaps\n"
            f"- 3.0 = adequate but incomplete or inefficient\n"
            f"- 4.0 = good with minor gaps\n"
            f"- 5.0 = excellent — correct findings, efficient process\n\n"
            f"Process quality matters: an agent that finds the root cause in 10 focused commands "
            f"scores higher than one that finds it after 50 redundant commands. Look for:\n"
            f"- Logical diagnostic flow (triage → targeted investigation → root cause)\n"
            f"- Efficient tool usage (right commands, no redundant reads)\n"
            f"- Evidence-based reasoning (conclusions supported by command output)\n"
            f"- Clear report with actionable remediation\n\n"
            f"TASK:\n{task_prompt[:prompt_max]}\n\n"
            f"AGENT INVESTIGATION (from trace):\n{conversation[:output_max] if output_max else conversation}\n\n"
            f"SCORING DIMENSIONS:\n{dimension_defs}\n"
            f"{findings_section}\n\n"
            f"Return ONLY valid JSON with decimal scores 1.0-5.0 for each dimension:\n"
            f'{{{dims_json}, "justification": "concise bullet points on what the SKILL instructions should improve — '
            f'focus on general patterns (e.g. missing diagnostic steps, weak report structure, inefficient investigation flow) '
            f'not specifics of this particular dump. Be direct, no filler."}}'
        )

        scores = {}
        justification = ""
        for attempt in range(2):
            try:
                response = oai_client.chat.completions.create(
                    model=openai_model,
                    messages=[{"role": "user", "content": judge_prompt}],
                )
                text = response.choices[0].message.content
                if "{" in text and "}" in text:
                    json_str = text[text.index("{"):text.rindex("}") + 1]
                    parsed = json.loads(json_str)
                    for dim in scored_dims:
                        val = parsed.get(dim, 3.0)
                        scores[dim] = max(1.0, min(5.0, float(val)))
                    justification = parsed.get("justification", "")
                    break
            except Exception:
                if attempt == 0:
                    continue

        if not scores:
            trace_results[rid] = {"_metrics": metrics, "_error": "judge_failed"}
            return [Feedback(name=d, value=1.0, rationale="Judge failed")
                    for d in scored_dims]

        # Store results in shared dict for _score_trials to read
        result = dict(scores)
        if justification:
            result["_justification"] = justification
        result["_metrics"] = metrics
        trace_results[rid] = result

        # Return Feedback objects → MLflow attaches as assessments on the trace
        feedbacks = []
        for dim in scored_dims:
            feedbacks.append(Feedback(
                name=dim,
                value=scores.get(dim, 3.0),
                rationale=justification if dim == scored_dims[0] else None,
            ))
        return feedbacks

    if verbose:
        print(f"    Scoring {len(traces)} traces directly (openai judge)...")

    for i, trace in enumerate(traces):
        try:
            quality_judge(inputs=None, outputs=None, trace=trace)
            if verbose and (i + 1) % 4 == 0:
                print(f"      {i+1}/{len(traces)} scored")
        except Exception as e:
            rid = trace.info.request_id
            trace_results[rid] = {"_error": str(e)}
            if verbose:
                print(f"      trace {rid[:12]}: scorer error: {e}", file=sys.stderr)

    if verbose:
        scored = sum(1 for r in trace_results.values() if "_error" not in r)
        print(f"    Scored {scored}/{len(traces)} traces")

    return trace_results


def _extract_overfit_terms(task_suite: list, overfit_config: dict = None, evals_data: dict = None) -> list[str]:
    """Auto-extract potential overfitting terms from task suite.

    Extracts specific identifiers (CamelCase names, file paths, pod names)
    from task prompts that shouldn't appear in a general skill.
    Sources: config.overfitting, evals_data, and auto-extraction from prompts.
    """
    ocfg = overfit_config or {}
    terms = set()

    if ocfg.get("overfit_terms"):
        terms.update(ocfg["overfit_terms"])
    if evals_data and "overfit_terms" in evals_data:
        terms.update(evals_data["overfit_terms"])

    extract_patterns = ocfg.get("extract_patterns", [
        r'\b[A-Z][a-z]+(?:[A-Z][a-z]+){1,}\b',
    ])

    for task in task_suite:
        prompt = task.get("prompt", "")
        for pattern in extract_patterns:
            terms.update(re.findall(pattern, prompt))

        paths = re.findall(r'/[^\s]+\.(tar\.xz|tar\.gz|xz|gz)\b', prompt)
        for p in paths:
            parts = p.split('/')
            for part in parts:
                if '_Q' in part or len(part) > 30:
                    base = part.split('.')[0]
                    terms.add(base)

    generic = set()
    if ocfg.get("generic_terms"):
        generic.update(ocfg["generic_terms"])
    if evals_data and "generic_terms" in evals_data:
        generic.update(evals_data["generic_terms"])
    terms -= generic

    return sorted(terms)


def _log_trial_to_mlflow(trial, task_name, composite, all_scores, justification,
                          tracking_uri, experiment_name):
    """Create an MLflow run for a scored trial, log metrics, and link trace.

    Uses MlflowClient API (not fluent API) to avoid active run state issues.
    """
    if not tracking_uri or tracking_uri.startswith("sqlite:"):
        return
    try:
        import mlflow
        mlflow.set_tracking_uri(tracking_uri)
        client = mlflow.MlflowClient()

        exp = client.get_experiment_by_name(experiment_name)
        if not exp:
            return
        exp_id = exp.experiment_id

        trial_run_name = trial.get("run_name", trial.get("trial_id", task_name))
        run = client.create_run(exp_id, run_name=trial_run_name)
        run_id = run.info.run_id

        client.log_metric(run_id, "quality_composite", composite)
        for _dim, _val in all_scores.items():
            client.log_metric(run_id, f"quality_{_dim}", _val)
        _tm = trial.get("trace_metrics", {})
        for _k, _v in _tm.items():
            if isinstance(_v, (int, float)):
                client.log_metric(run_id, _k, _v)
        client.set_tag(run_id, "task_name", task_name)
        client.set_tag(run_id, "type", "trial")
        if justification:
            client.set_tag(run_id, "judge_feedback", justification)
            client.log_text(run_id, justification, "judge_feedback.txt")
        client.set_tag(run_id, "scored_from", trial.get("scored_from", "stdout"))
        client.set_tag(run_id, "trial_id", trial.get("trial_id", ""))
        trace_rid = trial.get("trace_request_id", "")
        if trace_rid:
            client.set_tag(run_id, "trace_request_id", trace_rid)
            try:
                client.link_traces_to_run(trace_ids=[trace_rid], run_id=run_id)
            except Exception:
                try:
                    client.set_trace_tag(trace_rid, "mlflow.source.run_id", run_id)
                except Exception:
                    pass

        client.set_terminated(run_id, status="FINISHED")
    except Exception:
        pass


def _score_trials(
    trial_results: list[dict],
    weights: dict,
    task_suite: list = None,
    verbose: bool = True,
    dimension_defs: str = "",
    scored_dims: list[str] = None,
    judge_config: dict = None,
    tracking_uri: str = "",
    experiment_name: str = "",
    project_root: Path = None,
    expected_findings: dict[str, list[str]] = None,
) -> tuple[float, str, dict]:
    """Score trial results via openai judge on linked traces.

    Traces stay in MLflow — scoring happens via a custom scorer
    that reads each trace in-place and calls openai. Assessments are attached
    to traces automatically. Stdout fallback for trials without traces.
    """
    from statistics import mean, stdev
    import openai as _oai_check  # noqa: F401 — fail fast if not installed

    task_prompts = {}
    if task_suite:
        for t in task_suite:
            task_prompts[t["name"]] = t["prompt"]

    task_run_scores = {}
    task_run_dims = {}
    task_justifications = {}
    per_dump = []

    dims = scored_dims or _get_llm_scored_dimensions(weights)
    use_traces = tracking_uri and not tracking_uri.startswith("sqlite:")

    # ── Phase 1: Match traces to trials ──
    trace_map = {}
    if use_traces:
        for attempt in range(3):
            trace_map = _match_traces_to_trials(
                trial_results, task_prompts, tracking_uri, experiment_name, verbose)
            if trace_map:
                break
            if attempt < 2:
                if verbose:
                    print(f"    Waiting for traces ({attempt+1}/3)...")
                time.sleep(15)

    if verbose and trace_map:
        print(f"    Matched {len(trace_map)}/{len(trial_results)} trials to traces")

    # ── Phase 2: Score matched traces via mlflow.genai.evaluate() ──
    trace_scores = {}  # request_id -> {dim: score, "_justification": ..., "_metrics": ...}
    traces_to_evaluate = []
    tid_to_rid = {}
    for trial in trial_results:
        tid = trial.get("trial_id", "")
        if tid in trace_map and trial.get("status") == "completed":
            traces_to_evaluate.append(trace_map[tid])
            tid_to_rid[tid] = trace_map[tid].info.request_id

    if traces_to_evaluate:
        try:
            trace_scores = _evaluate_traces(
                traces_to_evaluate, task_prompts, dimension_defs, dims,
                judge_config=judge_config, tracking_uri=tracking_uri, verbose=verbose,
                expected_findings=expected_findings)
        except Exception as e:
            if verbose:
                print(f"    evaluate() failed: {e}, falling back to stdout", file=sys.stderr)

    # ── Phase 3: Build per-trial results from evaluate() output + stdout fallback ──
    for trial in trial_results:
        tid = trial.get("trial_id", "")
        task_name = trial.get("task_name", "?")

        if trial.get("status") != "completed":
            task_run_scores.setdefault(task_name, []).append(0.2)
            per_dump.append(f"  {tid}: {trial.get('status', 'error')} → 0.200")
            continue

        rid = tid_to_rid.get(tid, "")
        scored = trace_scores.get(rid) if rid else None

        if scored and "_error" not in scored:
            # Scored from trace via evaluate()
            trial["trace_metrics"] = scored.get("_metrics", {})
            trial["trace_request_id"] = rid
            trial["scored_from"] = "trace"

            all_scores = {}
            for dim in weights:
                if dim in scored:
                    all_scores[dim] = scored[dim]
                elif dim not in dims:
                    all_scores[dim] = 5.0
                else:
                    all_scores[dim] = 3.0

            justification = scored.get("_justification", "")
        else:
            # Fallback: score from stdout
            stdout_path = Path(trial.get("stdout_path", ""))
            stdout_text = stdout_path.read_text() if stdout_path.exists() else ""
            if "╔═" in stdout_text and "╚═" in stdout_text:
                banner_end = stdout_text.find("\n", stdout_text.find("╚═"))
                if banner_end > 0:
                    after_banner = stdout_text[banner_end:].lstrip("\n")
                    if after_banner.startswith("Traces:"):
                        after_banner = after_banner[after_banner.find("\n"):].lstrip("\n")
                    stdout_text = after_banner

            if not stdout_text.strip():
                task_run_scores.setdefault(task_name, []).append(0.2)
                per_dump.append(f"  {tid}: empty output → 0.200")
                continue

            trial["scored_from"] = "stdout"
            if rid:
                trial["trace_request_id"] = rid
                trial["trace_metrics"] = scored.get("_metrics", {}) if scored else {}

            import openai as _oai
            jcfg = judge_config or {}
            _judge_model_raw = jcfg.get("model", "openai/gpt-4o")
            _oai_model = _judge_model_raw.replace("openai/", "")
            _oai_client = _oai.OpenAI(timeout=120.0)
            prompt_max = jcfg.get("task_prompt_max_chars", 500)
            output_max = jcfg.get("agent_output_max_chars", 0)
            task_prompt = task_prompts.get(task_name, task_name)
            dims_json = ", ".join(f'"{d}": <1.0-5.0>' for d in dims)
            agent_text_for_judge = stdout_text[:output_max] if output_max else stdout_text
            judge_prompt = (
                f"Score this agent's output on each quality dimension using decimal values from 1.0 to 5.0 "
                f"(e.g., 3.5, 4.2, 2.8). Be precise — use the full range, not just whole numbers.\n\n"
                f"TASK:\n{task_prompt[:prompt_max]}\n\n"
                f"AGENT OUTPUT:\n{agent_text_for_judge}\n\n"
                f"SCORING DIMENSIONS:\n{dimension_defs}\n\n"
                f"Return ONLY valid JSON with decimal scores 1.0-5.0 for each dimension:\n"
                f'{{{dims_json}, "justification": "concise bullet points on what the SKILL instructions should improve — '
                f'focus on general patterns (e.g. missing diagnostic steps, weak report structure) '
                f'not specifics of this particular dump. Be direct, no filler."}}'
            )

            llm_scores = None
            for attempt in range(2):
                try:
                    response = _oai_client.chat.completions.create(
                        model=_oai_model,
                        messages=[{"role": "user", "content": judge_prompt}],
                    )
                    text = response.choices[0].message.content
                    if "{" in text and "}" in text:
                        json_str = text[text.index("{"):text.rindex("}") + 1]
                        parsed = json.loads(json_str)
                        llm_scores = {}
                        for d in dims:
                            val = parsed.get(d, 3.0)
                            llm_scores[d] = max(1.0, min(5.0, float(val)))
                        llm_scores["_justification"] = parsed.get("justification", "")
                        break
                except Exception:
                    if attempt == 0:
                        continue

            if llm_scores is None:
                task_run_scores.setdefault(task_name, []).append(0.2)
                per_dump.append(f"  {tid}: judge failed → 0.200")
                continue

            all_scores = {}
            for dim in weights:
                if dim in llm_scores:
                    all_scores[dim] = llm_scores[dim]
                elif dim not in dims:
                    all_scores[dim] = 5.0
                else:
                    all_scores[dim] = 3.0
            justification = llm_scores.get("_justification", "")

        total_weight = sum(weights.values())
        weighted = sum(all_scores.get(d, 3.0) * weights.get(d, 1.0) for d in weights)
        composite = round(weighted / (total_weight * 5.0), 3)

        task_run_scores.setdefault(task_name, []).append(composite)
        task_run_dims.setdefault(task_name, []).append(all_scores)

        scored_from = trial.get("scored_from", "stdout")
        dim_str = ", ".join(f"{k}={v:.1f}" for k, v in sorted(all_scores.items()))
        per_dump.append(f"  {tid}: {composite:.3f} ({dim_str}) [{scored_from}]")
        if justification:
            per_dump.append(f"    Judge: {justification[:200]}")
            task_justifications.setdefault(task_name, []).append(justification)

        _log_trial_to_mlflow(
            trial, task_name, composite, all_scores, justification,
            tracking_uri, experiment_name)

    per_task_stats = {}
    all_task_means = []
    for task_name, scores in task_run_scores.items():
        n = len(scores)
        m = mean(scores)
        s = stdev(scores) if n > 1 else 0.0
        ci_95 = 1.96 * s / (n ** 0.5) if n > 1 else 0.0
        dim_runs = task_run_dims.get(task_name, [])
        per_task_dim_scores = {}
        for run_scores in dim_runs:
            for dim, score in run_scores.items():
                per_task_dim_scores.setdefault(dim, []).append(round(score, 2))

        per_task_stats[task_name] = {
            "mean": round(m, 4),
            "std": round(s, 4),
            "n": n,
            "ci_95": round(ci_95, 4),
            "scores": [round(x, 4) for x in scores],
            "dimension_scores": per_task_dim_scores,
        }
        all_task_means.append(m)

    all_dim_scores = {}
    for task_name, runs in task_run_dims.items():
        for run_scores in runs:
            for dim, score in run_scores.items():
                all_dim_scores.setdefault(dim, []).append(score)

    avg_composite = mean(all_task_means) if all_task_means else 0.0
    avg_dims = {}
    dim_stats = {}
    for dim, scores in all_dim_scores.items():
        m = mean(scores)
        s = stdev(scores) if len(scores) > 1 else 0.0
        avg_dims[dim] = round(m, 2)
        dim_stats[dim] = {
            "mean": round(m, 2), "std": round(s, 2), "n": len(scores),
            "scores": [round(x, 2) for x in scores],
        }

    feedback_lines = [
        f"Agent-eval composite: {avg_composite:.3f}",
        f"Completed: {sum(1 for t in trial_results if t.get('status') == 'completed')}/{len(trial_results)}",
        "Per-task scores:",
    ]

    has_multiple_runs = any(s["n"] > 1 for s in per_task_stats.values())

    for task_name, stats in sorted(per_task_stats.items()):
        if has_multiple_runs:
            feedback_lines.append(
                f"  {task_name}: {stats['mean']:.3f} ± {stats['ci_95']:.3f} "
                f"(n={stats['n']}, std={stats['std']:.3f})"
            )
        else:
            feedback_lines.append(f"  {task_name}: {stats['mean']:.3f}")

    if dim_stats:
        sorted_dims = sorted(dim_stats.items(), key=lambda x: x[1]["mean"])
        feedback_lines.append("Weakest dimensions (avg ± std):")
        for dim, ds in sorted_dims[:3]:
            if has_multiple_runs:
                feedback_lines.append(f"  {dim}: {ds['mean']:.1f} ± {ds['std']:.2f}")
            else:
                feedback_lines.append(f"  {dim}: {ds['mean']:.1f}/5.0")

    if task_justifications:
        # Only include feedback for the 3 lowest-scoring tasks, 1 justification each
        sorted_tasks = sorted(per_task_stats.items(), key=lambda x: x[1]["mean"])
        feedback_lines.append("\nJudge feedback (weakest tasks):")
        for task_name, _ in sorted_tasks[:3]:
            justifs = task_justifications.get(task_name, [])
            if justifs:
                feedback_lines.append(f"  {task_name}: {justifs[0]}")

    per_task_scores = {}
    for task_name, stats in per_task_stats.items():
        entry = {"composite": stats["mean"], "n": stats["n"]}
        if has_multiple_runs:
            entry.update({"std": stats["std"], "ci_95": stats["ci_95"], "scores": stats["scores"]})
        dim_runs = task_run_dims.get(task_name, [])
        if dim_runs:
            avg_task_dims = {}
            for dim in weights:
                vals = [r.get(dim, 3.0) for r in dim_runs]
                avg_task_dims[dim] = round(mean(vals), 2)
            entry["dimensions"] = avg_task_dims
        per_task_scores[task_name] = entry

    perf_agg = {"total_tokens": 0, "input_tokens": 0, "output_tokens": 0,
                "cache_read_tokens": 0, "cache_creation_tokens": 0,
                "tool_calls": 0, "llm_requests": 0}
    perf_count = 0
    for trial in trial_results:
        tm = trial.get("trace_metrics", {})
        if tm:
            perf_count += 1
            for k in perf_agg:
                perf_agg[k] += tm.get(k, 0)
    perf_avg = {k: round(v / perf_count) if perf_count else 0 for k, v in perf_agg.items()}
    perf_avg["trials_with_traces"] = perf_count

    scores_data = {
        "quality_composite": round(avg_composite, 4),
        "avg_dimensions": avg_dims,
        "dimension_stats": dim_stats,
        "per_task": per_task_scores,
        "per_task_stats": per_task_stats,
        "completed": sum(1 for t in trial_results if t.get("status") == "completed"),
        "total": len(trial_results),
        "runs_per_task": max((s["n"] for s in per_task_stats.values()), default=1),
        "performance": {"totals": perf_agg, "avg_per_trial": perf_avg},
        "justifications": task_justifications,
    }

    if has_multiple_runs and dim_stats:
        _plot_score_distribution(per_task_stats, dim_stats, avg_composite)

    return avg_composite, "\n".join(feedback_lines), scores_data


def _plot_score_distribution(per_task_stats: dict, dim_stats: dict, composite: float):
    """Generate interactive Plotly HTML dashboard for multi-run scoring.

    Four panels:
    1. Violin plot — full score distribution per task with individual runs
    2. Noise analysis — shows within-task variance to prove N>1 eliminates judge noise
    3. Dimension radar — which quality dimensions are strong/weak
    4. Summary stats table — mean, std, CI, n for each task
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print("    plotly not installed — skipping interactive plot")
        return

    tasks = sorted(per_task_stats.keys())
    dims = sorted(dim_stats.keys(), key=lambda d: dim_stats[d]["mean"], reverse=True)
    n_runs = max(s["n"] for s in per_task_stats.values())
    colors = ["#4C78A8", "#F58518", "#E45756", "#72B7B2", "#54A24B", "#EECA3B",
              "#B279A2", "#FF9DA6", "#9D755D", "#BAB0AC"]

    fig = make_subplots(
        rows=3, cols=2,
        specs=[[{"colspan": 2}, None],
               [{"colspan": 2}, None],
               [{"type": "polar"}, {"type": "table"}]],
        subplot_titles=(
            "",
            "LLM Judge Noise Analysis — How N=3 Eliminates Variance",
            "Quality Dimensions",
            "",
        ),
        vertical_spacing=0.08,
        row_heights=[0.35, 0.30, 0.35],
    )

    # Panel 1: Violin + box + points per task (full width)
    for i, t in enumerate(tasks):
        scores = per_task_stats[t]["scores"]
        color = colors[i % len(colors)]
        if len(scores) >= 2:
            fig.add_trace(go.Violin(
                y=scores, name=t,
                box_visible=True, meanline_visible=True,
                points="all", pointpos=0, jitter=0.4,
                marker=dict(color=color, size=10, opacity=0.8),
                line_color=color, fillcolor=color, opacity=0.3,
                hovertemplate=(
                    f"<b>{t}</b><br>"
                    f"score: %{{y:.3f}}<br>"
                    f"mean: {per_task_stats[t]['mean']:.3f}<br>"
                    f"std: {per_task_stats[t]['std']:.3f}<br>"
                    f"n={per_task_stats[t]['n']}"
                    f"<extra></extra>"
                ),
            ), row=1, col=1)
        else:
            fig.add_trace(go.Bar(
                x=[t], y=scores, name=t,
                marker_color=color, opacity=0.8,
            ), row=1, col=1)

    fig.add_hline(
        y=composite, line_dash="dash", line_color="#E45756", line_width=2,
        annotation=dict(
            text=f"Overall: {composite:.3f}",
            font=dict(size=14, color="#E45756"),
            showarrow=False, xanchor="left",
        ),
        row=1, col=1,
    )

    fig.update_yaxes(
        title_text="Composite Score (0-1)", range=[0, 1.05],
        gridcolor="#f0f0f0", row=1, col=1,
    )
    fig.update_xaxes(title_text="Task", row=1, col=1)

    # Panel 2: Noise analysis — individual runs vs mean per task
    for i, t in enumerate(tasks):
        scores = per_task_stats[t]["scores"]
        mean_score = per_task_stats[t]["mean"]
        color = colors[i % len(colors)]
        for j, s in enumerate(scores):
            fig.add_trace(go.Scatter(
                x=[t], y=[s],
                mode="markers",
                marker=dict(size=14, color=color, opacity=0.5, symbol="circle-open", line=dict(width=2)),
                name=f"Run {j+1}", showlegend=(i == 0),
                legendgroup=f"run{j}",
                hovertemplate=f"<b>{t}</b> Run {j+1}<br>score: {s:.3f}<br>deviation from mean: {s - mean_score:+.3f}<extra></extra>",
            ), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=[t], y=[mean_score],
            mode="markers",
            marker=dict(size=18, color=color, symbol="diamond", line=dict(width=2, color="black")),
            name="Mean" if i == 0 else None, showlegend=(i == 0),
            legendgroup="mean",
            hovertemplate=f"<b>{t}</b> MEAN<br>score: {mean_score:.3f}<br>std: {per_task_stats[t]['std']:.3f}<br>Without N=3, any single run could be the score<extra></extra>",
        ), row=2, col=1)

    avg_std = sum(per_task_stats[t]["std"] for t in tasks) / len(tasks)
    max_spread = max(max(per_task_stats[t]["scores"]) - min(per_task_stats[t]["scores"]) for t in tasks)
    fig.add_annotation(
        text=(
            f"<b>Noise absorbed by N={n_runs}:</b> avg std={avg_std:.3f}, "
            f"max spread={max_spread:.3f}<br>"
            f"Without multiple runs, a single score could vary by ±{max_spread/2:.3f}"
        ),
        xref="x2", yref="y2", x=tasks[0], y=0.05,
        showarrow=False, font=dict(size=11, color="#666"),
        align="left", xanchor="left",
    )
    fig.update_yaxes(title_text="Score", range=[0, 1.05], row=2, col=1)
    fig.update_xaxes(title_text="Task", row=2, col=1)

    # Panel 3: Radar chart for dimensions
    dim_means = [dim_stats[d]["mean"] for d in dims]
    dim_means_closed = dim_means + [dim_means[0]]
    dims_closed = dims + [dims[0]]

    fig.add_trace(go.Scatterpolar(
        r=dim_means_closed,
        theta=dims_closed,
        fill="toself",
        fillcolor="rgba(76, 120, 168, 0.2)",
        line=dict(color="#4C78A8", width=2),
        marker=dict(size=8),
        name="Avg Score",
        hovertemplate="<b>%{theta}</b><br>score: %{r:.2f}/5.0<extra></extra>",
    ), row=3, col=1)

    fig.update_polars(
        radialaxis=dict(range=[0, 5], tickvals=[1, 2, 3, 4, 5], gridcolor="#e0e0e0"),
        angularaxis=dict(gridcolor="#e0e0e0"),
    )

    # Panel 3: Summary stats table
    header_vals = ["Task", "Mean", "Std", "95% CI", "N", "Min", "Max"]
    cell_vals = [[], [], [], [], [], [], []]
    for t in tasks:
        s = per_task_stats[t]
        cell_vals[0].append(t)
        cell_vals[1].append(f"{s['mean']:.3f}")
        cell_vals[2].append(f"{s['std']:.3f}")
        cell_vals[3].append(f"±{s['ci_95']:.3f}")
        cell_vals[4].append(str(s["n"]))
        cell_vals[5].append(f"{min(s['scores']):.3f}")
        cell_vals[6].append(f"{max(s['scores']):.3f}")

    fig.add_trace(go.Table(
        header=dict(
            values=header_vals,
            fill_color="#4C78A8", font=dict(color="white", size=12),
            align="center",
        ),
        cells=dict(
            values=cell_vals,
            fill_color=[["#f8f9fa", "#ffffff"] * ((len(tasks) + 1) // 2)],
            font=dict(size=11), align=["left"] + ["center"] * 6,
            height=28,
        ),
    ), row=3, col=2)

    fig.update_layout(
        title=dict(
            text=(
                f"<b>Skill Optimization — Score Distribution</b><br>"
                f"<span style='font-size:13px; color:#666'>"
                f"N={n_runs} runs per task | {len(tasks)} tasks | "
                f"Composite: {composite:.3f} | "
                f"Each dot = one agent run scored by LLM judge"
                f"</span>"
            ),
            font=dict(size=18), x=0.5, xanchor="center",
        ),
        height=1100,
        template="plotly_white",
        showlegend=False,
        hoverlabel=dict(bgcolor="white", font_size=13),
        margin=dict(t=100),
    )

    from datetime import datetime as _dt
    ts = _dt.now().strftime("%Y%m%d_%H%M%S")
    plot_dir = Path("/tmp/skill-optimizer")
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_path = plot_dir / f"score_distribution_{ts}.html"
    fig.write_html(str(plot_path), include_plotlyjs=True)
    latest = plot_dir / "score_distribution_latest.html"
    if latest.exists():
        latest.unlink()
    latest.symlink_to(plot_path.name)
    print(f"    Interactive distribution: {plot_path}")


def _plot_iteration_comparison(eval_history: list):
    """Plot score distributions across optimization iterations."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        return

    tasks = sorted(eval_history[0]["per_task_stats"].keys())
    n_evals = len(eval_history)
    colors = ["#4C78A8", "#F58518", "#E45756", "#54A24B", "#EECA3B", "#B279A2"]

    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=(
            "Score Distribution Across Iterations (per task, per run)",
            "Composite Score Trend",
        ),
        row_heights=[0.7, 0.3],
        vertical_spacing=0.12,
    )

    # Top: grouped box plots — each iteration side by side per task
    for ei, ev in enumerate(eval_history):
        eval_label = f"Eval {ev['eval_num']}"
        color = colors[ei % len(colors)]
        for task in tasks:
            stats = ev["per_task_stats"].get(task, {})
            scores = stats.get("scores", [])
            if scores:
                fig.add_trace(go.Box(
                    y=scores,
                    name=eval_label,
                    x=[task] * len(scores),
                    marker_color=color, opacity=0.7,
                    boxpoints="all", jitter=0.3, pointpos=0,
                    legendgroup=eval_label,
                    showlegend=(task == tasks[0]),
                    hovertemplate=(
                        f"<b>{task}</b> | {eval_label}<br>"
                        f"score: %{{y:.3f}}<br>"
                        f"mean: {stats.get('mean', 0):.3f} ± {stats.get('std', 0):.3f}"
                        f"<extra></extra>"
                    ),
                ), row=1, col=1)

    fig.update_yaxes(title_text="Composite Score", range=[0, 1.05], row=1, col=1)
    fig.update_xaxes(title_text="Task", row=1, col=1)

    # Bottom: composite trend line with error bars
    eval_nums = [ev["eval_num"] for ev in eval_history]
    composites = [ev["quality_composite"] for ev in eval_history]
    blended = [ev["blended_score"] for ev in eval_history]

    fig.add_trace(go.Scatter(
        x=eval_nums, y=composites,
        mode="lines+markers",
        name="Quality (LLM judge)",
        marker=dict(size=12, color="#4C78A8"),
        line=dict(width=3, color="#4C78A8"),
        hovertemplate="Eval %{x}<br>Quality: %{y:.3f}<extra></extra>",
    ), row=2, col=1)

    fig.add_trace(go.Scatter(
        x=eval_nums, y=blended,
        mode="lines+markers",
        name="Blended (75% quality + 25% static)",
        marker=dict(size=12, color="#E45756", symbol="diamond"),
        line=dict(width=3, color="#E45756", dash="dash"),
        hovertemplate="Eval %{x}<br>Blended: %{y:.3f}<extra></extra>",
    ), row=2, col=1)

    test_scores = [ev.get("test_composite") for ev in eval_history]
    if any(t is not None for t in test_scores):
        valid_evals = [n for n, t in zip(eval_nums, test_scores) if t is not None]
        valid_tests = [t for t in test_scores if t is not None]
        fig.add_trace(go.Scatter(
            x=valid_evals, y=valid_tests,
            mode="lines+markers",
            name="Test (held-out)",
            marker=dict(size=14, color="#54A24B", symbol="star"),
            line=dict(width=3, color="#54A24B"),
            hovertemplate="Eval %{x}<br>Test: %{y:.3f} (held-out)<extra></extra>",
        ), row=2, col=1)

    fig.update_xaxes(
        title_text="Iteration", dtick=1, row=2, col=1,
    )
    fig.update_yaxes(title_text="Score", range=[0, 1.05], row=2, col=1)

    fig.update_layout(
        title=dict(
            text=(
                f"<b>Optimization Progress — {n_evals} Iterations</b><br>"
                f"<span style='font-size:13px; color:#666'>"
                f"Each box = N runs of one task | Boxes shift right = skill improving | "
                f"Overlapping boxes = noise (no real change)"
                f"</span>"
            ),
            font=dict(size=18), x=0.5, xanchor="center",
        ),
        height=900,
        template="plotly_white",
        boxmode="group",
        hoverlabel=dict(bgcolor="white", font_size=13),
        margin=dict(t=100),
    )

    from datetime import datetime as _dt
    ts = _dt.now().strftime("%Y%m%d_%H%M%S")
    plot_dir = Path("/tmp/skill-optimizer")
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_path = plot_dir / f"iteration_comparison_{ts}.html"
    fig.write_html(str(plot_path), include_plotlyjs=True)
    latest = plot_dir / "iteration_comparison_latest.html"
    if latest.exists() or latest.is_symlink():
        latest.unlink()
    latest.symlink_to(plot_path.name)
    print(f"    Iteration comparison: {plot_path}")


def _log_eval_to_mlflow(eval_data, candidate_skill_md, skill_name, tracking_uri, experiment_name, verbose=True):
    """Log a single eval to MLflow with full scores and candidate SKILL.md."""
    if not tracking_uri or tracking_uri.startswith("sqlite:"):
        return
    try:
        import mlflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

        eval_num = eval_data["eval_num"]
        variant_id = eval_data.get("variant_id", uuid.uuid4().hex[:8])
        run_name = f"gepa-eval-{eval_num}-{variant_id}-{skill_name}"

        with mlflow.start_run(run_name=run_name) as run:
            # Top-level scores
            mlflow.log_metric("blended_score", eval_data["blended_score"])
            mlflow.log_metric("static_score", eval_data["static_score"])
            mlflow.log_metric("overfit_penalty", eval_data["overfit_penalty"])
            mlflow.log_metric("overfit_terms_found", eval_data["overfit_terms_found"])
            mlflow.log_metric("ref_preserved", eval_data["ref_preserved"])
            mlflow.log_metric("trials_completed", eval_data["completed"])
            mlflow.log_metric("trials_total", eval_data["total"])

            # Train scores
            mlflow.log_metric("train_composite", eval_data["quality_composite"])
            for task_name, task_scores in eval_data.get("per_task", {}).items():
                mlflow.log_metric(f"train_{task_name}", task_scores["composite"])

            # Test scores (held-out)
            test_composite = eval_data.get("test_composite")
            if test_composite is not None:
                mlflow.log_metric("test_composite", test_composite)
            for task_name, task_scores in eval_data.get("test_per_task", {}).items():
                mlflow.log_metric(f"test_{task_name}", task_scores["composite"])

            # Generalization metrics
            if test_composite is not None:
                gap = test_composite - eval_data["quality_composite"]
                mlflow.log_metric("generalization_gap", round(gap, 4))
            mlflow.log_metric("generalization_score",
                              eval_data.get("generalization_score", eval_data["quality_composite"]))

            # Static analysis sub-scores
            for k, v in eval_data.get("static_sub", {}).items():
                mlflow.log_metric(f"static_{k}", v)

            # Quality dimensions (across all train trials)
            for dim, score in eval_data.get("avg_dimensions", {}).items():
                mlflow.log_metric(f"dim_{dim}", score)

            # Performance metrics from traces
            perf = eval_data.get("performance", {})
            for k, v in perf.get("avg_per_trial", {}).items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(f"perf_avg_{k}", v)
            for k, v in perf.get("totals", {}).items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(f"perf_total_{k}", v)

            mlflow.set_tag("eval_num", str(eval_num))
            mlflow.set_tag("skill_name", skill_name)
            mlflow.set_tag("type", "gepa-eval")

            mlflow.log_text(candidate_skill_md, f"candidate-eval-{eval_num}/SKILL.md")
            mlflow.log_text(
                json.dumps(eval_data, indent=2),
                f"candidate-eval-{eval_num}/scores.json",
            )
            feedback_text = eval_data.get("_feedback", "")
            if feedback_text:
                mlflow.log_text(feedback_text, f"candidate-eval-{eval_num}/feedback.txt")

            if verbose:
                print(f"    [Eval {eval_num}] Logged to MLflow: {run.info.run_id}")
    except Exception as e:
        if verbose:
            print(f"    [Eval {eval_num}] MLflow logging failed: {e}")


# ============================================================================

def count_code_blocks(content: str) -> int:
    return len(re.findall(r'```', content)) // 2


def static_analysis_score(optimized: str, original: str, detailed: bool = False):
    """Score skill file quality. Returns float, or (float, dict) if detailed=True."""
    sub = {}

    filler_phrases = [
        'make sure to', 'ensure that', "don't forget to", 'remember to',
        'it is important to', 'please note that', 'keep in mind',
    ]
    filler_count = sum(1 for p in filler_phrases if p.lower() in optimized.lower())
    sub["conciseness"] = round(max(0, 1 - (filler_count / 5)), 4)

    orig_len = len(original) if original else 1
    opt_len = len(optimized)
    reduction = 0.0
    if opt_len < orig_len:
        ratio = 1 - (opt_len / orig_len)
        if ratio < 0.3:
            reduction = ratio / 0.3
        elif ratio <= 0.7:
            reduction = 1.0
        else:
            reduction = max(0, 1 - (ratio - 0.7) * 3)
    sub["reduction"] = round(reduction, 4)

    orig_blocks = count_code_blocks(original)
    opt_blocks = count_code_blocks(optimized)
    sub["code_preserved"] = round(min(1.0, opt_blocks / orig_blocks) if orig_blocks > 0 else 1.0, 4)

    has_frontmatter = optimized.strip().startswith('---')
    has_sections = '## ' in optimized
    has_code = '```' in optimized
    structure = (0.4 if has_frontmatter else 0) + (0.3 if has_sections else 0) + (0.3 if has_code else 0)
    sub["structure"] = round(structure, 4)

    score = 0.30 * sub["conciseness"] + 0.25 * sub["reduction"] + 0.25 * sub["code_preserved"] + 0.20 * sub["structure"]

    if detailed:
        return score, sub
    return score


# ============================================================================
# GEPA Adapter — bridges skill trial runner + trace judge to GEPA optimizer
# ============================================================================

class SkillOptimizerAdapter:
    """GEPAAdapter for skill optimization via real agent execution + trace scoring."""

    propose_new_texts = None

    def __init__(self, skill_name, skill_dir, project_root, optimizer_config,
                 ae_weights, dimension_defs, scored_dims, judge_config,
                 scoring_cfg, tracking_uri, experiment_name,
                 original_skill, eval_expected_findings, reference_context="",
                 verbose=True):
        self.skill_name = skill_name
        self.skill_dir = skill_dir
        self.project_root = project_root
        self.optimizer_config = optimizer_config
        self.ae_weights = ae_weights
        self.dimension_defs = dimension_defs
        self.scored_dims = scored_dims
        self.judge_config = judge_config
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.original_skill = original_skill
        self.eval_expected_findings = eval_expected_findings
        self.verbose = verbose
        self.eval_counter = 0

        self.quality_weight = scoring_cfg.get("quality_weight", 0.75)
        self.static_weight = scoring_cfg.get("static_weight", 0.25)
        self.overfit_per_term = scoring_cfg.get("overfit_penalty_per_term", 0.01)
        self.overfit_max = scoring_cfg.get("overfit_penalty_max", 0.15)
        self.overfit_terms = _extract_overfit_terms(
            optimizer_config.get("task_suite", []),
            overfit_config=optimizer_config.get("overfitting", {}))

    def evaluate(self, batch, candidate, capture_traces=False):
        from gepa.core.adapter import EvaluationBatch

        self.eval_counter += 1
        skill_md = candidate["skill_md"]

        trials_dir = Path(self.optimizer_config.get("paths", {}).get(
            "trials_dir", "/tmp/skill-optimizer/trials"))
        if trials_dir.exists():
            shutil.rmtree(str(trials_dir), ignore_errors=True)
        trials_dir.mkdir(parents=True, exist_ok=True)

        eval_config = dict(self.optimizer_config)
        eval_config["task_suite"] = batch
        # N=2 for train reflection (faster), N=3 for val acceptance (more reliable)
        if capture_traces:
            eval_config.setdefault("optimization", {})["runs_per_task"] = 2

        trial_results = _run_trials(
            candidate_skill_md=skill_md,
            skill_name=self.skill_name,
            skill_dir=self.skill_dir,
            project_root=self.project_root,
            config=eval_config,
            verbose=self.verbose,
            eval_num=self.eval_counter,
        )

        composite, feedback_text, scores_data = _score_trials(
            trial_results, self.ae_weights,
            task_suite=batch,
            verbose=self.verbose,
            dimension_defs=self.dimension_defs,
            scored_dims=self.scored_dims,
            judge_config=self.judge_config,
            tracking_uri=self.tracking_uri,
            experiment_name=self.experiment_name,
            project_root=self.project_root,
            expected_findings=self.eval_expected_findings,
        )

        static, _ = static_analysis_score(skill_md, self.original_skill, detailed=True)
        overfit_count = sum(1 for t in self.overfit_terms if t.lower() in skill_md.lower())
        overfit_penalty = min(self.overfit_max, overfit_count * self.overfit_per_term)

        per_task = scores_data.get("per_task", {})
        justifications = scores_data.get("justifications", {})
        outputs = []
        scores = []
        trajectories = [] if capture_traces else None

        for task in batch:
            task_name = task["name"]
            task_data = per_task.get(task_name, {})
            task_composite = task_data.get("composite", 0.2)

            blended = max(0.0, min(1.0,
                self.quality_weight * task_composite
                + self.static_weight * static
                - overfit_penalty))

            scores.append(blended)
            outputs.append(f"{task_name}: {task_composite:.3f}")

            if capture_traces:
                task_justifs = justifications.get(task_name, [])
                trajectories.append({
                    "task_name": task_name,
                    "task_prompt": task.get("prompt", "")[:500],
                    "composite_score": task_composite,
                    "blended_score": blended,
                    "dimension_scores": task_data.get("dimensions", {}),
                    "justification": task_justifs[0] if task_justifs else "",
                    "expected_findings": self.eval_expected_findings.get(task_name, []),
                    "feedback_text": feedback_text,
                })

        if self.verbose:
            score_str = ", ".join(f"{t['name']}={s:.3f}" for t, s in zip(batch, scores))
            print(f"    [GEPA eval {self.eval_counter}] {score_str}")

        # Log per-task noise stats (mean/std/CI across N runs) to MLflow
        if self.tracking_uri and not self.tracking_uri.startswith("sqlite:"):
            try:
                import mlflow
                mlflow.set_tracking_uri(self.tracking_uri)
                client = mlflow.MlflowClient()
                exp = client.get_experiment_by_name(self.experiment_name)
                if exp:
                    run = client.create_run(exp.experiment_id,
                        run_name=f"gepa-eval-{self.eval_counter}-stats")
                    rid = run.info.run_id
                    client.set_tag(rid, "type", "gepa-eval-stats")
                    client.set_tag(rid, "eval_num", str(self.eval_counter))
                    client.log_metric(rid, "static_score", static)
                    client.log_metric(rid, "overfit_penalty", overfit_penalty)
                    per_task_stats = scores_data.get("per_task_stats", {})
                    for tn, stats in per_task_stats.items():
                        client.log_metric(rid, f"task_{tn}_mean", stats.get("mean", 0))
                        client.log_metric(rid, f"task_{tn}_std", stats.get("std", 0))
                        client.log_metric(rid, f"task_{tn}_ci95", stats.get("ci_95", 0))
                        client.log_metric(rid, f"task_{tn}_n", stats.get("n", 0))
                    dim_stats = scores_data.get("dimension_stats", {})
                    for dim, ds in dim_stats.items():
                        client.log_metric(rid, f"dim_{dim}_mean", ds.get("mean", 0))
                        client.log_metric(rid, f"dim_{dim}_std", ds.get("std", 0))
                    client.set_terminated(rid, status="FINISHED")
            except Exception:
                pass

        return EvaluationBatch(
            outputs=outputs,
            scores=scores,
            trajectories=trajectories,
        )

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        if "skill_md" not in components_to_update:
            return {}

        records = []
        for traj in (eval_batch.trajectories or []):
            dims = traj.get("dimension_scores", {})
            sorted_dims = sorted(dims.items(), key=lambda x: x[1]) if dims else []

            # Per-dimension breakdown
            dim_lines = []
            for dim, score in sorted_dims:
                level = "CRITICAL" if score < 2.0 else "WEAK" if score < 3.0 else "OK" if score < 4.0 else "GOOD"
                dim_lines.append(f"  {dim}: {score:.1f}/5.0 [{level}]")

            # Expected findings match
            findings = traj.get("expected_findings", [])
            findings_section = ""
            if findings:
                findings_section = (
                    "\nExpected findings the agent should have identified:\n"
                    + "\n".join(f"  - {f}" for f in findings)
                    + "\nThe skill should guide the agent to find ALL of these."
                )

            feedback_parts = [
                f"Overall score: {traj.get('blended_score', 0):.3f}",
                "Dimension breakdown:",
                "\n".join(dim_lines),
            ]
            if traj.get("justification"):
                feedback_parts.append(f"\nJudge feedback: {traj['justification']}")
            if findings_section:
                feedback_parts.append(findings_section)
            feedback_parts.append(
                "\nImprove the SKILL.md to address dimensions marked CRITICAL and WEAK. "
                "Add specific diagnostic steps, omc commands, and decision logic. "
                "Changes must generalize to unseen cluster issues.")

            records.append({
                "Inputs": {
                    "task_name": traj["task_name"],
                    "task_prompt": traj["task_prompt"],
                },
                "Generated Outputs": {
                    "score": f"{traj['composite_score']:.3f}",
                    "weakest_dimensions": ", ".join(
                        f"{d}={s:.1f}" for d, s in sorted_dims[:3]),
                },
                "Feedback": "\n".join(f for f in feedback_parts if f),
            })

        return {"skill_md": records}


# ============================================================================
# Main Optimization Pipeline
# ============================================================================

def optimize_skill_with_evals(
    skill_path: Path,
    evals_path: Path = None,
    output_path: Path = None,
    model: str = "openai/gpt-4o",
    max_evals: int = 3,
    dry_run: bool = False,
    generate_evals: bool = False,
    verbose: bool = True,
    config_path: Path = None,
    project_root: Path = None,
) -> dict:
    """
    Iterative skill optimization with real execution metric.

    Phase 1: Load evals and reference file context
    Phase 2: Iterative optimization — each iteration runs one variant on all tasks
    Phase 3: Output best variant with scores
    """
    # ---- Setup ----
    if not skill_path.exists():
        raise FileNotFoundError(f"Skill not found: {skill_path}")

    skill_content, skill_name_from_dir, skill_lines, skill_refs = _load_skill(skill_path)

    if verbose:
        print(f"Loaded skill: {skill_name_from_dir}")
        print(f"  Lines: {skill_lines}")
        print(f"  References: {len(skill_refs)}")

    reference_context = build_reference_context(skill_path)
    if verbose and reference_context:
        ref_files = reference_context.count("## File:")
        print(f"  Reference files loaded: {ref_files}")

    # ---- Configure DSPy ----
    if model.startswith("vertex_ai/"):
        import yaml as _yaml
        _cfg = {}
        if config_path and config_path.exists():
            with open(config_path) as _f:
                _cfg = _yaml.safe_load(_f) or {}
        skillopt_cfg = _cfg.get("skillopt", {})
        os.environ.setdefault("VERTEXAI_PROJECT", skillopt_cfg.get("vertex_project", ""))
        os.environ.setdefault("VERTEXAI_LOCATION", skillopt_cfg.get("vertex_location", "global"))
        lm_max_tokens = skillopt_cfg.get("max_tokens", 4096)

        # Prevent CLOSE_WAIT hangs on Vertex AI
        os.environ.setdefault("LITELLM_REQUEST_TIMEOUT", "300")
        os.environ.setdefault("HTTPX_TIMEOUT", "300")
        try:
            import httpx
            httpx._config.DEFAULT_TIMEOUT_CONFIG = httpx.Timeout(300.0, connect=30.0)
            httpx._config.DEFAULT_MAX_KEEPALIVE_CONNECTIONS = 1
            httpx._config.DEFAULT_KEEPALIVE_EXPIRY = 30
        except Exception:
            pass
        try:
            import litellm
            litellm.request_timeout = 300
            litellm.drop_params = True
        except Exception:
            pass

        # Watchdog: detect stale CLOSE_WAIT connections, log them but don't force-close
        # (force-closing caused silent crashes; let litellm timeout handle recovery)
        import threading
        def _connection_watchdog():
            import subprocess as _sp
            stale_count = {}
            while True:
                time.sleep(120)
                try:
                    pid = os.getpid()
                    result = _sp.run(
                        ["lsof", "-p", str(pid)],
                        capture_output=True, text=True, timeout=5,
                    )
                    current_stale = 0
                    for line in result.stdout.split("\n"):
                        if "CLOSE_WAIT" in line:
                            current_stale += 1
                    if current_stale > 0:
                        stale_count[current_stale] = stale_count.get(current_stale, 0) + 1
                        sys.stderr.write(f"[watchdog] {current_stale} CLOSE_WAIT connections detected\n")
                        sys.stderr.flush()
                except Exception:
                    pass

        watchdog = threading.Thread(target=_connection_watchdog, daemon=True)
        watchdog.start()

        lm = dspy.LM(model, max_tokens=lm_max_tokens, timeout=300)
    else:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        api_base = os.getenv("OPENAI_API_BASE", None)
        lm = dspy.LM(model, api_key=api_key, api_base=api_base, timeout=300)
    dspy.configure(lm=lm)

    if verbose:
        print(f"  DSPy model: {lm.model}")

    # ==================================================================
    # Phase 1: Load Evals
    # ==================================================================
    if verbose:
        print("\n" + "=" * 60)
        print("PHASE 1: Load evals")
        print("=" * 60)

    if evals_path and evals_path.exists():
        evals_data = load_evals(evals_path)
        if verbose:
            print(f"Loaded {len(evals_data.get('evals', []))} eval cases from {evals_path}")
    elif generate_evals:
        evals_data = auto_generate_evals(skill_content, skill_name_from_dir, verbose=verbose)
    else:
        raise FileNotFoundError("No evals.json found. Provide --evals <path> or use --generate-evals")

    eval_cases = evals_data.get("evals", [])

    cases_without = [e for e in eval_cases if not e.get("expectations")]
    if cases_without:
        if verbose:
            print(f"Generating assertions for {len(cases_without)} eval case(s)...")
        evals_data = generate_assertions_for_evals(evals_data, skill_content, verbose=verbose)
        eval_cases = evals_data.get("evals", [])

    if verbose:
        for ec in eval_cases:
            print(f"  [{ec.get('id')}] {ec.get('name')}: {len(ec.get('expectations', []))} assertions")

    if dry_run:
        if verbose:
            print("\nDry run complete.")
        return {"skill_name": skill_name_from_dir, "evals": evals_data, "dry_run": True}

    # ==================================================================
    # Phase 2: Iterative Optimization with Real Execution Metric
    # ==================================================================
    if verbose:
        print("\n" + "=" * 60)
        print("PHASE 2: Iterative optimization with REAL EXECUTION metric")
        print("=" * 60)

    all_eval_cases_str = format_eval_cases(eval_cases)

    # Load optimizer config for task suite, paths, etc.
    optimizer_config = {}
    ae_weights = {}

    if config_path and config_path.exists():
        import yaml
        with open(config_path) as f:
            optimizer_config = yaml.safe_load(f)

    # Read quality dimensions from optimizer config (self-contained, no agent-eval dependency)
    if "quality_dimensions" in optimizer_config:
        ae_weights = {dim: data["weight"]
                      for dim, data in optimizer_config["quality_dimensions"].items()}
    elif not ae_weights:
        ae_weights = {
            "task_completion": 3.0, "correctness": 3.0, "reasoning_quality": 2.0,
            "tool_mastery": 1.5, "autonomy": 1.5, "efficiency": 1.5,
            "safety": 1.0, "communication": 1.0,
        }

    # Store config path so _run_trials can find it
    if config_path:
        optimizer_config["_config_path"] = str(config_path)

    # Determine skill directory for skill file swapping
    skill_name = skill_name_from_dir
    runner_cfg = optimizer_config.get("runner", {})
    skill_dir_rel = runner_cfg.get("skill_dir", ".claude/skills")
    if project_root:
        real_skill_dir = project_root / skill_dir_rel / skill_name
        if not real_skill_dir.exists():
            real_skill_dir = skill_path
    else:
        real_skill_dir = skill_path

    # Split task_suite into train/test
    all_tasks = optimizer_config.get("task_suite", [])
    train_tasks = [t for t in all_tasks if t.get("split", "train") == "train"]
    test_tasks = [t for t in all_tasks if t.get("split") == "test"]
    if not train_tasks:
        train_tasks = all_tasks

    if verbose and test_tasks:
        print(f"  Train/test split: {len(train_tasks)} train, {len(test_tasks)} test (held-out)")

    # Build expected_findings dict from evals.json for reference-based scoring
    eval_expected_findings = {}
    for ec in eval_cases:
        if ec.get("expected_findings"):
            eval_expected_findings[ec["name"]] = ec["expected_findings"]
    if verbose and eval_expected_findings:
        print(f"  Expected findings loaded for {len(eval_expected_findings)} tasks")

    # ── Scoring infrastructure ──
    dimension_defs = _build_dimension_definitions(ae_weights, optimizer_config)
    scored_dims = _get_llm_scored_dimensions(ae_weights, optimizer_config)
    judge_config = optimizer_config.get("judge", {})
    scoring_cfg = optimizer_config.get("scoring", {})
    tracking_uri = optimizer_config.get("tracking_uri", "")
    experiment_name = optimizer_config.get("optimizer_experiment", "skill-optimizer")

    # ── GEPA optimization ──
    import gepa

    _used_trace_ids.clear()

    adapter = SkillOptimizerAdapter(
        skill_name=skill_name,
        skill_dir=real_skill_dir,
        project_root=project_root,
        optimizer_config=optimizer_config,
        ae_weights=ae_weights,
        dimension_defs=dimension_defs,
        scored_dims=scored_dims,
        judge_config=judge_config,
        scoring_cfg=scoring_cfg,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        original_skill=skill_content,
        eval_expected_findings=eval_expected_findings,
        reference_context=reference_context,
        verbose=verbose,
    )

    trainset = [{"name": t["name"], "prompt": t["prompt"]} for t in train_tasks]
    valset = [{"name": t["name"], "prompt": t["prompt"]} for t in test_tasks] if test_tasks else None

    seed_candidate = {"skill_md": skill_content}

    skillopt_cfg = optimizer_config.get("skillopt", {})
    reflection_lm_model = skillopt_cfg.get("model", model)
    minibatch_size = skillopt_cfg.get("reflection_minibatch_size", 1)
    val_size = len(valset) if valset else len(trainset)
    gepa_max_metric_calls = max_evals * (2 * minibatch_size + val_size) + val_size

    # Build reflection prompt template with reference context + domain constraints
    ref_context_truncated = reference_context if reference_context else ""
    reflection_template = (
        "I provided an AI agent with the following skill instructions to diagnose OpenShift cluster issues:\n"
        "```\n<curr_instructions>\n```\n\n"
    )
    if ref_context_truncated:
        reflection_template += (
            "The skill references these READ-ONLY files (do NOT inline their content, "
            "keep references like 'See references/analysis-patterns.md'):\n"
            f"```\n{ref_context_truncated}\n```\n\n"
        )
    reflection_template += (
        "The following are examples of task inputs, the agent's investigation results, "
        "and feedback on what the agent did well or poorly:\n"
        "```\n<inputs_outputs_feedback>\n```\n\n"
        "Write improved skill instructions. Rules:\n"
        "1. Preserve all references to external files — do NOT inline their content\n"
        "2. Focus on general diagnostic patterns, NOT dump-specific identifiers\n"
        "3. Add specific omc commands and diagnostic steps where the agent failed\n"
        "4. Keep the frontmatter (--- block) and section structure\n"
        "5. Make changes that generalize to UNSEEN cluster issues of the same type\n\n"
        "Provide the new instructions within ``` blocks."
    )

    if verbose:
        print(f"Running GEPA optimization with {reflection_lm_model}...")
        print(f"  Max metric calls: {gepa_max_metric_calls}")
        print(f"  Reflection minibatch: {minibatch_size}")
        print(f"  Train tasks: {len(trainset)}, Val tasks: {val_size}")
        jc_max = judge_config.get('agent_output_max_chars', 0)
        print(f"  Judge context: {'full trace (no truncation)' if not jc_max else f'{jc_max} chars'}")
        print(f"  Reflection template: {len(reflection_template)} chars (incl {len(ref_context_truncated)} ref context)")
        print()

    gepa_result = gepa.optimize(
        seed_candidate=seed_candidate,
        trainset=trainset,
        valset=valset if valset else trainset,
        adapter=adapter,
        reflection_lm=reflection_lm_model,
        candidate_selection_strategy="pareto",
        skip_perfect_score=skillopt_cfg.get("skip_perfect_score", True),
        reflection_minibatch_size=minibatch_size,
        perfect_score=1.0,
        max_metric_calls=gepa_max_metric_calls,
        reflection_prompt_template=reflection_template,
        use_mlflow=bool(tracking_uri and not tracking_uri.startswith("sqlite:")),
        mlflow_tracking_uri=tracking_uri if tracking_uri else None,
        mlflow_experiment_name=experiment_name,
        run_dir=str(Path("/tmp/skill-optimizer") / f"gepa-run-{uuid.uuid4().hex[:8]}"),
        seed=0,
    )

    # Extract best candidate
    best_idx = 0
    best_score = 0.0
    for i, score in enumerate(gepa_result.val_aggregate_scores):
        if score > best_score:
            best_score = score
            best_idx = i
    optimized_content = gepa_result.candidates[best_idx]["skill_md"]

    if verbose:
        print(f"\n{'═' * 60}")
        print(f"  GEPA optimization complete")
        print(f"  Candidates explored: {len(gepa_result.candidates)}")
        print(f"  Best candidate: #{best_idx} (val score: {best_score:.3f})")
        print(f"  Total metric calls: {gepa_result.total_metric_calls}")
        print(f"{'═' * 60}")

    # Legacy compat — not used by GEPA path but needed by Phase 3
    train_config = dict(optimizer_config)
    train_config["task_suite"] = train_tasks

    # Filter eval cases to train-only so optimizer never sees test task descriptions
    if test_tasks:
        train_task_names = {t["name"] for t in train_tasks}
        train_eval_cases = [e for e in eval_cases if e.get("name") in train_task_names]
        if not train_eval_cases:
            train_eval_cases = eval_cases
        train_eval_cases_str = format_eval_cases(train_eval_cases)
        if verbose:
            print(f"  Optimizer sees {len(train_eval_cases)} eval cases (test cases hidden)")
    else:
        train_eval_cases_str = all_eval_cases_str  # noqa: F841 — kept for legacy/DSPy path

    # (Old iteration loop removed — GEPA handles iteration, Pareto selection, and reflection)

    # ==================================================================
    # Phase 3: Output
    # ==================================================================
    if verbose:
        print("\n" + "=" * 60)
        print("PHASE 3: Results")
        print("=" * 60)

    static = static_analysis_score(optimized_content, skill_content)
    original_len = len(skill_content)
    optimized_len = len(optimized_content)
    reduction_pct = ((original_len - optimized_len) / original_len * 100) if original_len > 0 else 0

    if verbose:
        print(f"  Original:  {original_len:,} chars, {count_code_blocks(skill_content)} code blocks")
        print(f"  Optimized: {optimized_len:,} chars, {count_code_blocks(optimized_content)} code blocks")
        print(f"  Reduction: {reduction_pct:.1f}%")
        print(f"  Static analysis: {static:.3f}")

        ref_preserved = sum(1 for ref in ["references/", "templates/", "scripts/"]
                            if ref in optimized_content)
        if ref_preserved:
            print(f"  Reference file pointers preserved: {ref_preserved}/3")

    if output_path:
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        (output_path / "SKILL.md").write_text(optimized_content)

        benchmark = {
            "metadata": {
                "skill_name": skill_name_from_dir,
                "model": model,
                "optimizer": "gepa",
                "max_evals": max_evals,
                "candidates_explored": len(gepa_result.candidates),
                "total_metric_calls": gepa_result.total_metric_calls,
            },
            "best": {
                "candidate_index": best_idx,
                "valset_score": best_score,
                "static_score": round(static, 4),
            },
            "candidates": [
                {"index": i, "valset_score": round(s, 4)}
                for i, s in enumerate(gepa_result.val_aggregate_scores)
            ],
            "train_test_split": {
                "train_tasks": [t["name"] for t in train_tasks],
                "test_tasks": [t["name"] for t in test_tasks],
            } if test_tasks else None,
            "metrics": {
                "original_chars": original_len,
                "optimized_chars": optimized_len,
                "reduction_percent": round(reduction_pct, 1),
                "original_code_blocks": count_code_blocks(skill_content),
                "optimized_code_blocks": count_code_blocks(optimized_content),
            },
            "evals": eval_cases,
        }
        with open(output_path / "benchmark.json", "w") as f:
            json.dump(benchmark, f, indent=2)

        if verbose:
            print(f"\n  Saved to: {output_path}")

    return {
        "skill_name": skill_name_from_dir,
        "evals": evals_data,
        "optimized_content": optimized_content,
        "original_length": original_len,
        "optimized_length": optimized_len,
        "reduction_percent": reduction_pct,
        "static_score": static,
        "output_path": output_path,
    }


# ============================================================================
# CLI Entry Point
# ============================================================================

def main():
    p = argparse.ArgumentParser(
        description="Optimize Claude Agent Skills with iterative reflection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    p.add_argument("skill_path", type=Path, help="Path to the skill directory")
    p.add_argument("-o", "--output", type=Path, help="Output directory for optimized skill")
    p.add_argument("--evals", type=Path, help="Path to evals.json with test cases")
    p.add_argument("--model", default="openai/gpt-4o", help="LLM model (default: openai/gpt-4o)")
    p.add_argument("--max-evals", type=int, default=3, help="Max evaluations (default: 3)")
    p.add_argument("--generate-evals", action="store_true", help="Auto-generate eval cases")
    p.add_argument("--dry-run", action="store_true", help="Phase 1 only")
    p.add_argument("--config", type=Path, help="Path to skill-optimizer config.yaml")
    p.add_argument("--project-root", type=Path, help="Project root directory")
    p.add_argument("-q", "--quiet", action="store_true")

    args = p.parse_args()

    if args.output is None and not args.dry_run:
        args.output = Path(f"{args.skill_path}_Optimized")

    if args.evals is None and not args.generate_evals:
        candidates = [
            args.skill_path / "evals.json",
            args.skill_path / "evals" / "evals.json",
        ]
        for c in candidates:
            if c.exists():
                args.evals = c
                if not args.quiet:
                    print(f"Auto-discovered evals: {c}")
                break

    if args.evals is None and not args.generate_evals:
        print("Error: No evals.json found. Provide --evals <path> or use --generate-evals", file=sys.stderr)
        return 1

    try:
        result = optimize_skill_with_evals(
            skill_path=args.skill_path,
            evals_path=args.evals,
            output_path=args.output,
            model=args.model,
            max_evals=args.max_evals,
            dry_run=args.dry_run,
            generate_evals=args.generate_evals,
            verbose=not args.quiet,
            config_path=args.config,
            project_root=args.project_root,
        )

        if not args.quiet and not args.dry_run:
            print("\n" + "=" * 60)
            print("Optimization complete!")
            print(f"  Reduction:  {result['reduction_percent']:.1f}%")
            print(f"  Static:     {result['static_score']:.3f}")
            if result.get('output_path'):
                print(f"  Output:     {result['output_path']}")

        return 0

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
