#!/usr/bin/env python3
"""Run a skill variant on all tasks in parallel.

Usage:
    python3 run_parallel.py <skill_name> <config.yaml> <project_root> <variant_dir>

Swaps the variant's SKILL.md into the skill directory, runs all tasks
in parallel, restores the original, and writes results to trials_dir.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml


def run_single_trial(args):
    trial_id, prompt, project_root, trials_dir, trial_timeout, variant_name, task_name, mlflow_url, experiment_name, tracing_scripts, runner_command, runner_env = args

    env = os.environ.copy()
    if runner_env:
        env.update(runner_env)
    env["TRIAL_ID"] = trial_id

    run_name = f"opt-{trial_id}"
    use_tracing = mlflow_url and not mlflow_url.startswith("sqlite:")

    start_time = time.time()
    timed_out = False

    cmd_parts = runner_command.split()

    try:
        if use_tracing:
            start_script = str(Path(tracing_scripts) / "start-traced.sh")
            agent_base_cmd = " ".join(cmd_parts) if cmd_parts else "claude -p"
            cmd = [start_script, "--user", "skill-optimizer", "--mlflow-url", mlflow_url,
                   "--experiment-name", experiment_name, "--run-name", run_name,
                   "--trial-id", trial_id,
                   "--command", agent_base_cmd, "--", prompt]
            result = subprocess.run(cmd, capture_output=True, text=True,
                                    cwd=project_root, env=env, timeout=trial_timeout)
        else:
            result = subprocess.run(cmd_parts + [prompt], capture_output=True, text=True,
                                    cwd=project_root, env=env, timeout=trial_timeout)
    except subprocess.TimeoutExpired as e:
        timed_out = True
        stdout = (e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")) if e.stdout else ""
        result = type("R", (), {"returncode": 1, "stdout": stdout, "stderr": ""})()

    wall_clock = time.time() - start_time
    status = "timeout" if timed_out else ("completed" if result.returncode == 0 else "failed")

    trial_out = Path(trials_dir) / trial_id
    trial_out.mkdir(parents=True, exist_ok=True)

    trial_info = {
        "trial_id": trial_id, "variant_id": variant_name, "task_name": task_name,
        "run_name": run_name, "status": status, "exit_code": result.returncode,
        "wall_clock_s": round(wall_clock, 1), "timed_out": timed_out,
    }
    (trial_out / "trial_info.json").write_text(json.dumps(trial_info, indent=2))
    if result.stdout:
        (trial_out / "stdout.txt").write_text(result.stdout)

    return trial_id, status, round(wall_clock, 1)


def main():
    if len(sys.argv) < 5:
        print("Usage: python3 run_parallel.py <skill_name> <config.yaml> <project_root> <variant_dir>")
        sys.exit(1)

    skill_name = sys.argv[1]
    config_path = sys.argv[2]
    project_root = Path(sys.argv[3])
    variant_dir = Path(sys.argv[4])

    with open(config_path) as f:
        config = yaml.safe_load(f)

    tasks = config.get("task_suite", [])
    if not tasks:
        print("ERROR: No tasks in task_suite")
        sys.exit(1)

    trial_timeout = int(config.get("optimization", {}).get("trial_timeout", 1800))
    trials_dir = config["paths"]["trials_dir"]
    mlflow_url = config.get("tracking_uri", "")
    experiment = config.get("optimizer_experiment", "skill-optimizer")
    tracing_scripts = str(project_root / config["paths"]["mlflow_tracing_scripts"])
    variant_name = variant_dir.name

    runner_cfg = config.get("runner", {})
    runner_command = runner_cfg.get("command", "claude -p")
    runner_env = runner_cfg.get("env", {})
    skill_dir_rel = runner_cfg.get("skill_dir", ".claude/skills")
    skill_file = runner_cfg.get("skill_file", "SKILL.md")

    # Pre-create MLflow experiment to avoid race condition
    if mlflow_url and not mlflow_url.startswith("sqlite:"):
        try:
            import requests
            resp = requests.post(f"{mlflow_url}/api/2.0/mlflow/experiments/create",
                                 json={"name": experiment}, timeout=10)
            if resp.status_code == 200:
                print(f"Pre-created experiment '{experiment}'")
            elif "RESOURCE_ALREADY_EXISTS" in resp.text:
                print(f"Experiment '{experiment}' already exists")
        except Exception:
            pass

    # Swap skill file
    skill_dir = project_root / skill_dir_rel / skill_name
    original = skill_dir / skill_file
    backup = skill_dir / f"{skill_file}.optimizer-backup"
    variant_skill = variant_dir / skill_file

    if not variant_skill.exists():
        print(f"ERROR: {variant_skill} not found")
        sys.exit(1)

    shutil.copy2(str(original), str(backup))
    shutil.copy2(str(variant_skill), str(original))

    print(f"\n{'='*60}")
    print(f"Variant: {variant_name} (swapped SKILL.md)")
    print(f"{'='*60}")
    runs_per_task = int(config.get("optimization", {}).get("runs_per_task", 1))
    max_parallel = int(config.get("optimization", {}).get("max_parallel", 6))
    total_trials = len(tasks) * runs_per_task
    print(f"Launching {total_trials} trials ({len(tasks)} tasks × {runs_per_task} runs), max {max_parallel} parallel...")

    try:
        trial_args = []
        for t in tasks:
            for run_idx in range(runs_per_task):
                suffix = f"-r{run_idx}" if runs_per_task > 1 else ""
                trial_args.append((
                    f"{variant_name}-{t['name']}{suffix}", t["prompt"], str(project_root),
                    trials_dir, trial_timeout, variant_name, t["name"],
                    mlflow_url, experiment, tracing_scripts,
                    runner_command, runner_env,
                ))

        results = []
        with ProcessPoolExecutor(max_workers=min(len(trial_args), max_parallel)) as executor:
            futures = {executor.submit(run_single_trial, a): a[0] for a in trial_args}
            for future in as_completed(futures):
                try:
                    tid, status, wall = future.result()
                    results.append({"trial_id": tid, "status": status, "wall_clock_s": wall})
                    icon = "OK" if status == "completed" else "TIMEOUT" if status == "timeout" else "FAIL"
                    print(f"  [{icon}] {tid}: {wall}s")
                except Exception as e:
                    print(f"  [ERR] {futures[future]}: {e}")

        completed = sum(1 for r in results if r["status"] == "completed")
        avg_wall = 0
        walls = [r["wall_clock_s"] for r in results if r["status"] == "completed"]
        if walls:
            avg_wall = sum(walls) / len(walls)

        print(f"Batch done: {completed}/{len(results)} completed in {max(walls) if walls else 0:.0f}s")
        print(f"Restored original SKILL.md")
        print(f"\n{'='*60}")
        print(f"SUMMARY")
        print(f"{'='*60}")
        print(f"  {variant_name}: {completed} ok, "
              f"{sum(1 for r in results if r['status'] == 'timeout')} timeout, "
              f"{sum(1 for r in results if r['status'] == 'failed')} failed, "
              f"avg {avg_wall:.0f}s")

        summary_path = Path(trials_dir) / "parallel_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps({variant_name: results}, indent=2))
        print(f"\nFull results: {summary_path}")

    finally:
        if backup.exists():
            shutil.copy2(str(backup), str(original))
            backup.unlink()


if __name__ == "__main__":
    main()
