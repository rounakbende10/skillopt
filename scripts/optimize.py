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
import subprocess
import sys
import time
import uuid
from pathlib import Path

import dspy
import yaml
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


def _run_trials(
    candidate_skill_md: str,
    skill_name: str,
    project_root: Path,
    config: dict,
    verbose: bool = True,
    eval_num: int = 0,
    variant_label: str = "",
) -> list[dict]:
    """Swap SKILL.md, run all dumps in parallel, return trial results."""
    variant_id = variant_label or f"eval{eval_num}-{uuid.uuid4().hex[:8]}"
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

    tmp_config_path = variant_dir / "run_config.yaml"
    with open(tmp_config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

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
    results = []
    for task in tasks:
        for run_idx in range(runs_per_task):
            suffix = f"-r{run_idx}" if runs_per_task > 1 else ""
            trial_id = f"{variant_name}-{task['name']}{suffix}"
            trial_dir = trials_dir / trial_id
            info_path = trial_dir / "trial_info.json"
            if info_path.exists():
                with open(info_path) as f:
                    info = json.load(f)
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




def _match_traces_to_trials(
    trial_results: list[dict],
    tracking_uri: str,
    experiment_name: str,
    trials_dir: str = "/tmp/skill-optimizer/trials",
    verbose: bool = True,
):
    """Match MLflow OTEL traces to trial results by session.id grouping.

    Each claude -p run gets a unique session.id. We group traces by session,
    find the interaction trace with user_prompt, match to a trial by prompt
    content. Since each session is unique, N>1 runs of the same task match
    correctly.

    Returns dict mapping trial_id -> Trace object (the root/richest trace per session).
    """
    import mlflow
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(experiment_name)
    if not exp:
        return {}

    matched = {}
    for trial in trial_results:
        if trial.get("status") != "completed":
            continue
        tid = trial.get("trial_id", "")
        task_name = trial.get("task_name", "")
        if not tid:
            continue

        trial_dir = Path(trials_dir) / tid
        session_id = ""
        try:
            session_id = (trial_dir / "session_id.txt").read_text().strip()
        except Exception:
            pass

        if not session_id:
            if verbose:
                print(f"    UNMATCHED {task_name} — no session_id.txt in {tid[:20]}")
            continue

        # Search traces by session_id
        try:
            traces = client.search_traces(
                experiment_ids=[exp.experiment_id],
                filter_string=f'metadata.`mlflow.trace.session` = \'"{session_id}"\'',
                max_results=50,
            )
        except Exception:
            traces = []

        if traces:
            best_trace = max(traces, key=lambda t: len(t.data.spans) if t.data.spans else 0)
            matched[tid] = best_trace
            if verbose:
                print(f"    matched {task_name} -> session {session_id[:12]}... "
                      f"{len(traces)} traces (best: {len(best_trace.data.spans)} spans)")
        else:
            if verbose:
                print(f"    UNMATCHED {task_name} — no traces for session {session_id[:12]}")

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
    judge_model = jcfg.get("model", "openai/gpt-4o")

    import litellm as _litellm_judge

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
        if not conversation:
            trace_results[rid] = {"_metrics": metrics,
                                  "_error": "empty_trace: no spans contained conversation data"}
            return [Feedback(name=d, value=1.0, rationale="Empty trace") for d in scored_dims]
        if len(conversation) < 500:
            trace_results[rid] = {"_metrics": metrics,
                                  "_error": f"trace_too_short: only {len(conversation)} chars extracted (min 500)"}
            return [Feedback(name=d, value=1.0, rationale="Trace too short") for d in scored_dims]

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
            f"TASK:\n{task_prompt}\n\n"
            f"AGENT INVESTIGATION (from trace):\n{conversation}\n\n"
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
                response = _litellm_judge.completion(
                    model=judge_model,
                    messages=[{"role": "user", "content": judge_prompt}],
                    timeout=600,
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
            except Exception as e:
                err = str(e).lower()
                if "rate limit" in err or "rate_limit" in err or "429" in err:
                    raise RuntimeError(
                        f"Judge hit rate limit (prompt: {len(judge_prompt)} chars). "
                        f"Set pass_traces_to_reflection: false in config."
                    ) from e
                if "context length" in err or "too many tokens" in err or "token limit" in err:
                    raise RuntimeError(
                        f"Judge prompt exceeds model context ({len(judge_prompt)} chars). "
                        f"Set pass_traces_to_reflection: false in config."
                    ) from e
                if attempt == 0:
                    continue

        if not scores:
            trace_results[rid] = {"_metrics": metrics,
                                  "_error": "judge_response_unparseable: no valid JSON scores after 2 attempts"}
            return [Feedback(name=d, value=1.0, rationale="Judge response unparseable")
                    for d in scored_dims]

        # Store results in shared dict for _score_trials to read
        result = dict(scores)
        if justification:
            result["_justification"] = justification
        result["_metrics"] = metrics
        result["_conversation"] = conversation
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
            err = str(e).lower()
            if "timeout" in err or "timed out" in err:
                error_type = f"scorer_timeout: {e}"
            elif "connection" in err or "socket" in err:
                error_type = f"scorer_connection_error: {e}"
            elif "auth" in err or "401" in err or "403" in err:
                error_type = f"scorer_auth_error: {e}"
            else:
                error_type = f"scorer_exception: {e}"
            trace_results[rid] = {"_error": error_type}
            if verbose:
                print(f"      trace {rid[:12]}: {error_type}", file=sys.stderr)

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

        paths = re.findall(r'(/[^\s]+\.(?:tar\.xz|tar\.gz|xz|gz))\b', prompt)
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


def _classify_trial_failure(trial: dict) -> str:
    """Build a specific skip reason from exit code and stdout content."""
    status = trial.get("status", "error")
    exit_code = trial.get("exit_code", -1)
    stdout_path = trial.get("stdout_path", "")

    if status == "timeout":
        wall = trial.get("wall_clock_s", 0)
        return f"trial_timeout: agent exceeded time limit after {wall:.0f}s"

    stdout_tail = ""
    if stdout_path:
        try:
            with open(stdout_path) as f:
                lines = f.readlines()
                stdout_tail = " ".join(l.strip() for l in lines[-5:]).lower()
        except Exception:
            pass

    if exit_code == 143:
        return "trial_killed: process received SIGTERM (exit 143)"
    if exit_code == 137:
        return "trial_oom_killed: process received SIGKILL (exit 137), likely OOM"
    if exit_code == 139:
        return "trial_segfault: process crashed with SIGSEGV (exit 139)"

    if "socket" in stdout_tail or "connection was closed" in stdout_tail:
        return f"trial_socket_error: API connection dropped (exit {exit_code})"
    if "rate limit" in stdout_tail or "429" in stdout_tail:
        return f"trial_rate_limited: API rate limit hit (exit {exit_code})"
    if "unauthorized" in stdout_tail or "401" in stdout_tail or "api key" in stdout_tail:
        return f"trial_auth_error: API authentication failed (exit {exit_code})"
    if "overloaded" in stdout_tail or "503" in stdout_tail or "529" in stdout_tail:
        return f"trial_api_overloaded: API server overloaded (exit {exit_code})"

    return f"trial_failed: exit code {exit_code}"


def _log_trial_to_mlflow(trial, task_name, composite, all_scores, justification,
                          tracking_uri, experiment_name, skip_reason=None):
    """Create an MLflow run for a scored or skipped trial."""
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

        try:
            client.set_tag(run_id, "task_name", task_name)
            client.set_tag(run_id, "trial_id", trial.get("trial_id", ""))
            if skip_reason:
                client.set_tag(run_id, "type", "trial-skipped")
                client.set_tag(run_id, "skip_reason", skip_reason)
                client.log_metric(run_id, "skipped", 1)
            else:
                client.set_tag(run_id, "type", "trial")
                client.log_metric(run_id, "quality_composite", composite)
                for _dim, _val in all_scores.items():
                    client.log_metric(run_id, f"quality_{_dim}", _val)
                _tm = trial.get("trace_metrics", {})
                for _k, _v in _tm.items():
                    if isinstance(_v, (int, float)):
                        client.log_metric(run_id, _k, _v)
                if justification:
                    client.set_tag(run_id, "judge_feedback", justification)
                    client.log_text(run_id, justification, "judge_feedback.txt")
                client.set_tag(run_id, "scored_from", trial.get("scored_from", "stdout"))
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
        finally:
            run_status = "FAILED" if skip_reason else "FINISHED"
            client.set_terminated(run_id, status=run_status)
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
    trials_dir: str = "/tmp/skill-optimizer/trials",
    expected_findings: dict[str, list[str]] = None,
) -> tuple[float, str, dict]:
    """Score trial results via openai judge on linked traces.

    Traces stay in MLflow — scoring happens via a custom scorer
    that reads each trace in-place and calls openai. Assessments are attached
    to traces automatically. Stdout fallback for trials without traces.
    """
    from statistics import mean, stdev
    task_prompts = {}
    if task_suite:
        for t in task_suite:
            task_prompts[t["name"]] = t["prompt"]

    task_run_scores = {}
    task_run_dims = {}
    task_justifications = {}
    task_conversations = {}
    per_dump = []

    dims = scored_dims or _get_llm_scored_dimensions(weights)
    use_traces = tracking_uri and not tracking_uri.startswith("sqlite:")

    # ── Phase 1: Match traces to trials ──
    trace_map = {}
    if use_traces:
        for attempt in range(3):
            trace_map = _match_traces_to_trials(
                trial_results, tracking_uri, experiment_name,
                trials_dir=trials_dir, verbose=verbose)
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

    # ── Phase 3: Build per-trial results from trace scoring ──
    skipped_trials = []
    for trial in trial_results:
        tid = trial.get("trial_id", "")
        task_name = trial.get("task_name", "?")

        rid = tid_to_rid.get(tid, "")
        scored = trace_scores.get(rid) if rid else None

        if scored and "_error" not in scored:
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
            if scored and "_error" in scored:
                skip_reason = scored["_error"]
            elif trial.get("status") != "completed":
                skip_reason = _classify_trial_failure(trial)
            else:
                skip_reason = "no_trace_matched: session had no OTEL traces in MLflow"
            skipped_trials.append({"trial_id": tid, "task_name": task_name, "reason": skip_reason})
            per_dump.append(f"  {tid}: SKIPPED from stats — {skip_reason}")
            _log_trial_to_mlflow(trial, task_name, 0.0, {}, "",
                                 tracking_uri, experiment_name,
                                 skip_reason=skip_reason)
            continue

        total_weight = sum(weights.values())
        weighted = sum(all_scores.get(d, 3.0) * weights.get(d, 1.0) for d in weights)
        composite = round(weighted / (total_weight * 5.0), 3)

        task_run_scores.setdefault(task_name, []).append(composite)
        task_run_dims.setdefault(task_name, []).append(all_scores)

        trace_conv = scored.get("_conversation", "") if scored and "_error" not in scored else ""
        if trace_conv:
            task_conversations.setdefault(task_name, []).append(trace_conv)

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

    scored_count = sum(len(s.get("scores", [])) for s in per_task_stats.values())
    feedback_lines = [
        f"Agent-eval composite: {avg_composite:.3f}",
        f"Scored: {scored_count}/{len(trial_results)}"
        + (f" ({len(skipped_trials)} skipped)" if skipped_trials else ""),
        "Per-task scores:",
    ]
    if skipped_trials:
        feedback_lines.append("Skipped trials:")
        for st in skipped_trials:
            feedback_lines.append(f"  {st['task_name']}: {st['reason']}")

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
        composite = stats["mean"] - stats.get("ci_95", 0.0)
        entry = {"composite": round(composite, 4), "mean": stats["mean"], "n": stats["n"]}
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
        "scored": scored_count,
        "total": len(trial_results),
        "skipped_count": len(skipped_trials),
        "skipped_trials": skipped_trials,
        "runs_per_task": max((s["n"] for s in per_task_stats.values()), default=1),
        "performance": {"totals": perf_agg, "avg_per_trial": perf_avg},
        "justifications": task_justifications,
        "conversations": task_conversations,
    }

    return avg_composite, "\n".join(feedback_lines), scores_data


def count_code_blocks(content: str) -> int:
    return len(re.findall(r'```', content)) // 2


def static_analysis_score(optimized: str, original: str, detailed: bool = False):
    """Score skill file quality. Returns float, or (float, dict) if detailed=True."""
    sub = {}

    filler_phrases = [
        'make sure to', 'ensure that', "don't forget to", 'remember to',
        'it is important to', 'please note that', 'keep in mind',
        'it is worth noting', 'be aware that', 'importantly',
        'note that', 'you should always', 'always make sure', 'do not forget',
    ]
    lower = optimized.lower()
    filler_count = sum(lower.count(p) for p in filler_phrases)
    total_lines = optimized.count('\n') + 1
    density = filler_count / max(1, total_lines / 100)
    sub["conciseness"] = round(max(0, 1 - density * 0.15), 4)

    orig_len = len(original) if original else 1
    opt_len = len(optimized)
    ratio = opt_len / orig_len
    if ratio <= 1.0:
        shrink = 1 - ratio
        reduction = 0.5 + min(0.5, shrink / 0.6 * 0.5)
    else:
        growth = ratio - 1.0
        reduction = max(0.3, 0.5 - growth * 0.5)
    sub["reduction"] = round(reduction, 4)

    orig_blocks = count_code_blocks(original)
    opt_blocks = count_code_blocks(optimized)
    block_ratio = opt_blocks / orig_blocks if orig_blocks > 0 else 1.0
    if block_ratio <= 1.2:
        sub["code_preserved"] = round(min(1.0, block_ratio), 4)
    else:
        sub["code_preserved"] = round(max(0.3, 1.0 - (block_ratio - 1.2) * 1.5), 4)

    has_frontmatter = optimized.strip().startswith('---')
    section_count = optimized.count('\n## ')
    block_count = len(re.findall(r'```', optimized)) // 2
    structure = ((0.3 if has_frontmatter else 0)
                 + min(1.0, section_count / 5) * 0.4
                 + min(1.0, block_count / 8) * 0.3)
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

    def __init__(self, skill_name, project_root, optimizer_config,
                 ae_weights, dimension_defs, scored_dims, judge_config,
                 scoring_cfg, tracking_uri, experiment_name,
                 original_skill, eval_expected_findings,
                 verbose=True):
        self.skill_name = skill_name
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

        skillopt_cfg = optimizer_config.get("skillopt", {})
        self.pass_traces = skillopt_cfg.get("pass_traces_to_reflection", False)
        self.overfit_terms = _extract_overfit_terms(
            optimizer_config.get("task_suite", []),
            overfit_config=optimizer_config.get("overfitting", {}))

    def evaluate(self, batch, candidate, capture_traces=False):
        from gepa.core.adapter import EvaluationBatch

        self.eval_counter += 1
        skill_md = candidate["skill_md"]

        # Detect phase for clear naming
        train_names = {t["name"] for t in self.optimizer_config.get("task_suite", [])
                       if t.get("split", "train") == "train"}
        batch_names = {t["name"] for t in batch}
        is_train = bool(batch_names & train_names)

        if not hasattr(self, '_cycle'):
            self._cycle = 0
            self._awaiting_mutant = False

        if self.eval_counter == 1 and not is_train:
            phase = "seed-valset"
        elif is_train and not self._awaiting_mutant:
            self._cycle += 1
            self._awaiting_mutant = True
            phase = f"cycle{self._cycle}-baseline"
        elif is_train and self._awaiting_mutant:
            self._awaiting_mutant = False
            phase = f"cycle{self._cycle}-mutant"
        elif not is_train:
            phase = f"cycle{self._cycle}-valset-recheck"
        else:
            phase = f"eval{self.eval_counter}"

        variant_label = f"{phase}-{uuid.uuid4().hex[:6]}"

        trials_base = Path(self.optimizer_config.get("paths", {}).get(
            "trials_dir", "/tmp/skill-optimizer/trials"))
        trials_dir = trials_base / f"eval-{self.eval_counter}"
        trials_dir.mkdir(parents=True, exist_ok=True)

        eval_config = dict(self.optimizer_config)
        eval_config["task_suite"] = batch
        if capture_traces:
            eval_config.setdefault("optimization", {})["runs_per_task"] = 2

        if self.verbose:
            print(f"    [{phase}] eval {self.eval_counter}")

        trial_results = _run_trials(
            candidate_skill_md=skill_md,
            skill_name=self.skill_name,
            project_root=self.project_root,
            config=eval_config,
            verbose=self.verbose,
            eval_num=self.eval_counter,
            variant_label=variant_label,
        )

        trials_dir_cfg = self.optimizer_config.get("paths", {}).get(
            "trials_dir", "/tmp/skill-optimizer/trials")

        _, feedback_text, scores_data = _score_trials(
            trial_results, self.ae_weights,
            task_suite=batch,
            verbose=self.verbose,
            dimension_defs=self.dimension_defs,
            scored_dims=self.scored_dims,
            judge_config=self.judge_config,
            tracking_uri=self.tracking_uri,
            experiment_name=self.experiment_name,
            trials_dir=trials_dir_cfg,
            expected_findings=self.eval_expected_findings,
        )

        static, static_breakdown = static_analysis_score(skill_md, self.original_skill, detailed=True)
        overfit_count = sum(1 for t in self.overfit_terms if t.lower() in skill_md.lower())
        overfit_penalty = min(self.overfit_max, overfit_count * self.overfit_per_term)

        per_task = scores_data.get("per_task", {})
        justifications = scores_data.get("justifications", {})
        conversations = scores_data.get("conversations", {})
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
                traj_entry = {
                    "task_name": task_name,
                    "task_prompt": task.get("prompt", "")[:500],
                    "composite_score": task_composite,
                    "blended_score": blended,
                    "dimension_scores": task_data.get("dimensions", {}),
                    "justification": task_justifs[0] if task_justifs else "",
                    "expected_findings": self.eval_expected_findings.get(task_name, []),
                    "feedback_text": feedback_text,
                    "static_breakdown": static_breakdown,
                }
                if self.pass_traces:
                    task_convs = conversations.get(task_name, [])
                    if task_convs:
                        traj_entry["trace_conversations"] = task_convs
                trajectories.append(traj_entry)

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
                        run_name=f"{phase}-stats")
                    rid = run.info.run_id
                    client.set_tag(rid, "type", "gepa-eval-stats")
                    client.set_tag(rid, "eval_num", str(self.eval_counter))
                    client.log_metric(rid, "static_score", static)
                    client.log_metric(rid, "overfit_penalty", overfit_penalty)
                    skipped_count = scores_data.get("skipped_count", 0)
                    if skipped_count:
                        client.log_metric(rid, "trials_skipped", skipped_count)
                    per_task_stats = scores_data.get("per_task_stats", {})
                    quality_composites = []
                    for tn, stats in per_task_stats.items():
                        task_mean = stats.get("mean", 0)
                        task_ci95 = stats.get("ci_95", 0)
                        task_lcb = task_mean - task_ci95
                        quality_composites.append(task_lcb)
                        task_blended = max(0.0, min(1.0,
                            self.quality_weight * task_lcb
                            + self.static_weight * static
                            - overfit_penalty))
                        client.log_metric(rid, f"task_{tn}_mean", round(task_mean, 4))
                        client.log_metric(rid, f"task_{tn}_lcb", round(task_lcb, 4))
                        client.log_metric(rid, f"task_{tn}_blended", round(task_blended, 4))
                        client.log_metric(rid, f"task_{tn}_std", stats.get("std", 0))
                        client.log_metric(rid, f"task_{tn}_ci95", task_ci95)
                        client.log_metric(rid, f"task_{tn}_n", stats.get("n", 0))
                    if quality_composites:
                        avg_lcb = sum(quality_composites) / len(quality_composites)
                        avg_blended = max(0.0, min(1.0,
                            self.quality_weight * avg_lcb
                            + self.static_weight * static
                            - overfit_penalty))
                        client.log_metric(rid, "quality_lcb_mean", round(avg_lcb, 4))
                        client.log_metric(rid, "blended_mean", round(avg_blended, 4))
                    dim_stats = scores_data.get("dimension_stats", {})
                    for dim, ds in dim_stats.items():
                        client.log_metric(rid, f"dim_{dim}_mean", ds.get("mean", 0))
                        client.log_metric(rid, f"dim_{dim}_std", ds.get("std", 0))
                    client.set_terminated(rid, status="FINISHED")
            except Exception:
                pass

        # Reset litellm's httpx pool to prevent CLOSE_WAIT poisoning
        # The next call (reflection LM) needs a fresh connection
        try:
            import litellm
            if hasattr(litellm, '_client_session') and litellm._client_session:
                litellm._client_session.close()
                litellm._client_session = None
            litellm.client_session = None
            litellm.aclient_session = None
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

        skill_md = candidate.get("skill_md", "")
        skill_sections = self._extract_sections(skill_md)

        records = []
        for traj in (eval_batch.trajectories or []):
            dims = traj.get("dimension_scores", {})
            sorted_dims = sorted(dims.items(), key=lambda x: x[1]) if dims else []

            dim_lines = []
            for dim, score in sorted_dims:
                level = "CRITICAL" if score < 2.0 else "WEAK" if score < 3.0 else "OK" if score < 4.0 else "GOOD"
                dim_lines.append(f"  {dim}: {score:.1f}/5.0 [{level}]")

            findings = traj.get("expected_findings", [])
            findings_section = ""
            if findings:
                findings_section = (
                    "\nExpected findings the agent should have identified:\n"
                    + "\n".join(f"  - {f}" for f in findings)
                    + "\nThe skill should guide the agent to find ALL of these."
                )

            weak_dims = [(d, s) for d, s in sorted_dims if s < 3.0]
            relevant_sections = self._map_dims_to_sections(weak_dims, skill_sections)

            feedback_parts = [
                f"Overall score: {traj.get('blended_score', 0):.3f} ({int(self.quality_weight*100)}% quality + {int(self.static_weight*100)}% static)",
                "Quality dimension breakdown:",
                "\n".join(dim_lines),
            ]

            sb = traj.get("static_breakdown", {})
            if sb:
                static_lines = []
                for comp, val in sorted(sb.items(), key=lambda x: x[1]):
                    level = "CRITICAL" if val < 0.3 else "WEAK" if val < 0.6 else "OK" if val < 0.8 else "GOOD"
                    hint = {
                        "conciseness": "remove filler phrases — each occurrence is penalized",
                        "reduction": "skill length vs original — growth is acceptable, aggressive compression not required",
                        "code_preserved": "keep code blocks; avoid adding unnecessary ones",
                        "structure": "use multiple ## sections and code blocks for well-organized content",
                    }.get(comp, "")
                    static_lines.append(f"  {comp}: {val:.2f} [{level}]" + (f" — {hint}" if hint and level in ("CRITICAL", "WEAK") else ""))
                feedback_parts.append("\nSkill file quality breakdown (25% of score):")
                feedback_parts.extend(static_lines)

            if relevant_sections:
                feedback_parts.append("\nSkill sections most relevant to weak dimensions:")
                for dim_name, section_header in relevant_sections:
                    feedback_parts.append(f"  {dim_name} → {section_header}")

            # Judge justification disabled — reflection LM has full traces and can derive insights directly
            # if traj.get("justification"):
            #     feedback_parts.append(f"\nJudge feedback: {traj['justification']}")
            if findings_section:
                feedback_parts.append(findings_section)
            qw = int(self.quality_weight * 100)
            sw = int(self.static_weight * 100)
            feedback_parts.append(
                f"\nImprove the SKILL.md to address ALL areas marked CRITICAL and WEAK — "
                f"both quality dimensions ({qw}% of score) and skill file quality ({sw}% of score). "
                f"Changes must generalize to unseen cluster issues.")

            if traj.get("trace_conversations"):
                trace_section = "\n\nAGENT INVESTIGATION TRACES (from real execution):\n"
                for i, conv in enumerate(traj["trace_conversations"]):
                    trace_section += f"\n--- Run {i+1} ---\n{conv}\n"
                feedback_parts.append(trace_section)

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

    @staticmethod
    def _extract_sections(skill_md: str) -> list[tuple[str, str]]:
        sections = []
        current_header = ""
        current_lines = []
        for line in skill_md.split("\n"):
            if line.startswith("## ") and not line.startswith("### "):
                if current_header:
                    sections.append((current_header, "\n".join(current_lines)))
                current_header = line
                current_lines = []
            else:
                current_lines.append(line)
        if current_header:
            sections.append((current_header, "\n".join(current_lines)))
        return sections

    @staticmethod
    def _map_dims_to_sections(
        weak_dims: list[tuple[str, float]],
        sections: list[tuple[str, str]],
    ) -> list[tuple[str, str]]:
        dim_keywords = {
            "task_completion": ["workflow", "steps", "checklist", "output", "report", "deliverable"],
            "correctness": ["root cause", "diagnosis", "evidence", "findings", "correlation"],
            "reasoning_quality": ["triage", "logic", "decision", "prioriti", "symptom"],
            "tool_mastery": ["omc", "command", "tool", "script", "kubectl", "oc "],
            "efficiency": ["focus", "redundant", "unnecessary", "targeted", "scope"],
            "communication": ["report", "format", "template", "structure", "section", "summary"],
        }
        results = []
        for dim_name, _ in weak_dims:
            keywords = dim_keywords.get(dim_name, [])
            if not keywords or not sections:
                continue
            best_section = ""
            best_score = 0
            for header, content in sections:
                combined = (header + " " + content).lower()
                hits = sum(1 for kw in keywords if kw in combined)
                if hits > best_score:
                    best_score = hits
                    best_section = header
            if best_section and best_score > 0:
                results.append((dim_name, best_section))
        return results


# ============================================================================
# Main Optimization Pipeline
# ============================================================================

def optimize_skill_with_evals(
    skill_path: Path,
    evals_path: Path = None,
    output_path: Path = None,
    max_iterations: int = None,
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

    # ---- Load config & configure DSPy ----
    optimizer_config = {}
    if config_path and config_path.exists():
        with open(config_path) as f:
            optimizer_config = yaml.safe_load(f) or {}

    skillopt_cfg = optimizer_config.get("skillopt", {})
    model = skillopt_cfg.get("model", "openai/gpt-4o")

    if model.startswith("vertex_ai/"):
        os.environ.setdefault("VERTEXAI_PROJECT", skillopt_cfg.get("vertex_project", ""))
        os.environ.setdefault("VERTEXAI_LOCATION", skillopt_cfg.get("vertex_location", "global"))
        lm_max_tokens = skillopt_cfg.get("max_tokens", 4096)

        # Prevent CLOSE_WAIT hangs on Vertex AI
        os.environ.setdefault("LITELLM_REQUEST_TIMEOUT", "600")
        os.environ.setdefault("HTTPX_TIMEOUT", "600")
        try:
            import httpx
            httpx._config.DEFAULT_TIMEOUT_CONFIG = httpx.Timeout(300.0, connect=30.0)
            httpx._config.DEFAULT_MAX_KEEPALIVE_CONNECTIONS = 1
            httpx._config.DEFAULT_KEEPALIVE_EXPIRY = 30
        except Exception:
            pass
        try:
            import litellm
            litellm.request_timeout = 600
            litellm.drop_params = True
            litellm.client_session = None
            litellm.aclient_session = None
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

        lm = dspy.LM(model, max_tokens=lm_max_tokens, timeout=600)
    else:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        api_base = os.getenv("OPENAI_API_BASE", None)
        lm = dspy.LM(model, api_key=api_key, api_base=api_base, timeout=600)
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
    else:
        raise FileNotFoundError("No evals.json found. Provide --evals <path>")

    eval_cases = evals_data.get("evals", [])

    if verbose:
        for ec in eval_cases:
            findings = len(ec.get("expected_findings", []))
            print(f"  {ec.get('name')}: {findings} expected findings")

    # ==================================================================
    # Phase 2: Iterative Optimization with Real Execution Metric
    # ==================================================================
    if verbose:
        print("\n" + "=" * 60)
        print("PHASE 2: Iterative optimization with REAL EXECUTION metric")
        print("=" * 60)


    ae_weights = {}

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

    skill_name = skill_name_from_dir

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

    adapter = SkillOptimizerAdapter(
        skill_name=skill_name,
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
        verbose=verbose,
    )

    trainset = [{"name": t["name"], "prompt": t["prompt"]} for t in train_tasks]
    valset = [{"name": t["name"], "prompt": t["prompt"]} for t in test_tasks] if test_tasks else None

    seed_candidate = {"skill_md": skill_content}

    skillopt_cfg = optimizer_config.get("skillopt", {})
    reflection_lm_model = model
    minibatch_size = skillopt_cfg.get("reflection_minibatch_size", 1)
    val_size = len(valset) if valset else len(trainset)
    if max_iterations is None:
        max_iterations = skillopt_cfg.get("max_iterations", 6)

    def _stop_after_iterations(gepa_state):
        return gepa_state.i >= max_iterations - 1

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
        print(f"  Max iterations: {max_iterations} (exact, via stop_callback)")
        print(f"  Reflection minibatch: {minibatch_size}")
        print(f"  Train tasks: {len(trainset)}, Val tasks: {val_size}")
        print(f"  Judge model: {judge_config.get('model', 'openai/gpt-4o')}")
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
        stop_callbacks=_stop_after_iterations,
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
                "max_iterations": max_iterations,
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
    p.add_argument("--max-iterations", type=int, default=None, help="Number of GEPA reflect-mutate-check cycles (default: from config or 6)")
    p.add_argument("--config", type=Path, help="Path to skill-optimizer config.yaml")
    p.add_argument("--project-root", type=Path, help="Project root directory")
    p.add_argument("-q", "--quiet", action="store_true")

    args = p.parse_args()

    if args.output is None:
        args.output = Path(f"{args.skill_path}_Optimized")

    if args.evals is None and args.config:
        cfg = yaml.safe_load(open(args.config)) or {}
        config_evals = cfg.get("paths", {}).get("evals", "")
        if config_evals:
            args.evals = Path(config_evals)
            if not args.evals.is_absolute() and args.project_root:
                args.evals = args.project_root / args.evals

    if args.evals is None:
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

    if args.evals is None:
        print("Error: No evals.json found. Set paths.evals in config or provide --evals <path>", file=sys.stderr)
        return 1

    try:
        result = optimize_skill_with_evals(
            skill_path=args.skill_path,
            evals_path=args.evals,
            output_path=args.output,
            max_iterations=args.max_iterations,
            verbose=not args.quiet,
            config_path=args.config,
            project_root=args.project_root,
        )

        if not args.quiet:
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
