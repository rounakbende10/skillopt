#!/usr/bin/env bash
#
# Launch Claude Code with OpenTelemetry tracing to MLflow.
# Self-contained: no hooks, no settings.json modifications.
# After Claude exits, uploads artifacts and links traces automatically.
#
# Usage:
#   ./start-claude-traced.sh --user <USER_ID> [OPTIONS]
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(pwd)"

# ── Defaults ──────────────────────────────────────────────────────────────────
MLFLOW_URL=""
EXPERIMENT_ID=""
EXPERIMENT_NAME=""
USER_ID=""
RUN_NAME=""
TRIAL_ID=""
AGENT_COMMAND="claude"
VERBOSE=0

# ── Parse arguments ──────────────────────────────────────────────────────────
usage() {
    echo "Usage: $0 --user <USER_ID> --mlflow-url <URL> --experiment-name <NAME> --run-name <NAME>"
    echo ""
    echo "Required:"
    echo "  --user, -u <USER_ID>         Unique user identifier (e.g. name, email, LDAP ID)"
    echo "  --mlflow-url <URL>           MLflow server URL"
    echo "  --experiment-name <NAME>     MLflow experiment name"
    echo "  --run-name, -n <NAME>        Run name for this session"
    echo ""
    echo "Optional:"
    echo "  --experiment-id, -e <ID>     MLflow experiment ID (skips name lookup)"
    echo "  --command, -c <CMD>          Agent CLI command (default: claude)"
    echo "  --verbose, -v                Include raw API request/response bodies in traces"
    echo "  --help, -h                   Show this help"
    exit 1
}

needs_arg() { if [[ $# -lt 2 || "$2" == --* ]]; then echo "ERROR: $1 requires a value"; usage; fi; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --user|-u)
            needs_arg "$@"; USER_ID="$2"; shift 2 ;;
        --mlflow-url)
            needs_arg "$@"; MLFLOW_URL="$2"; shift 2 ;;
        --experiment-id|-e)
            needs_arg "$@"; EXPERIMENT_ID="$2"; shift 2 ;;
        --experiment-name)
            needs_arg "$@"; EXPERIMENT_NAME="$2"; shift 2 ;;
        --run-name|-n)
            needs_arg "$@"; RUN_NAME="$2"; shift 2 ;;
        --trial-id)
            needs_arg "$@"; TRIAL_ID="$2"; shift 2 ;;
        --command|-c)
            needs_arg "$@"; AGENT_COMMAND="$2"; shift 2 ;;
        --verbose|-v)
            VERBOSE=1; shift ;;
        --help|-h)
            usage ;;
        --)
            shift; break ;;
        *)
            echo "ERROR: Unknown option: $1"
            usage ;;
    esac
done

# ── Validate required args ───────────────────────────────────────────────────
if [ -z "${USER_ID}" ]; then
    echo "ERROR: --user <USER_ID> is required."
    echo ""
    echo "  This identifier tags every trace so sessions can be filtered by user."
    echo "  Use your name, email, or any unique ID your team agrees on."
    echo ""
    usage
fi

if [ -z "${MLFLOW_URL}" ]; then
    echo "ERROR: --mlflow-url <URL> is required."
    usage
fi

if [ -z "${EXPERIMENT_NAME}" ] && [ -z "${EXPERIMENT_ID}" ]; then
    echo "ERROR: --experiment-name <NAME> is required."
    usage
fi

if [ -z "${RUN_NAME}" ]; then
    echo "ERROR: --run-name <NAME> is required."
    usage
fi

# ── Find python3 with mlflow ────────────────────────────────────────────────
PYTHON3=""
for candidate in "${PROJECT_DIR}/.venv/bin/python3" "$(which python3 2>/dev/null)" "python3"; do
    if [ -n "${candidate}" ] && [ -x "${candidate}" ] && "${candidate}" -c "import mlflow" 2>/dev/null; then
        PYTHON3="${candidate}"
        break
    fi
done
if [ -z "${PYTHON3}" ]; then
    echo "ERROR: No python3 with mlflow found. Install with: pip3 install 'mlflow>=3.6'"
    exit 1
fi

# ── Resolve experiment ID via REST API ──────────────────────────────────────
if [ -z "${EXPERIMENT_ID}" ]; then
    ENCODED_NAME=$(${PYTHON3} -c "import urllib.parse; print(urllib.parse.quote('${EXPERIMENT_NAME}'))")

    # Try to find existing experiment
    EXPERIMENT_ID=$(curl -s --max-time 5 \
        "${MLFLOW_URL}/api/2.0/mlflow/experiments/get-by-name?experiment_name=${ENCODED_NAME}" 2>/dev/null \
        | ${PYTHON3} -c "import sys,json; print(json.load(sys.stdin)['experiment']['experiment_id'])" 2>/dev/null || true)

    # If not found, create it
    if [ -z "${EXPERIMENT_ID}" ]; then
        EXPERIMENT_ID=$(curl -s --max-time 5 -X POST \
            "${MLFLOW_URL}/api/2.0/mlflow/experiments/create" \
            -H 'Content-Type: application/json' \
            -d "{\"name\":\"${EXPERIMENT_NAME}\"}" 2>/dev/null \
            | ${PYTHON3} -c "import sys,json; print(json.load(sys.stdin)['experiment_id'])" 2>/dev/null || true)
        if [ -n "${EXPERIMENT_ID}" ]; then
            echo "INFO: Created experiment '${EXPERIMENT_NAME}' (ID=${EXPERIMENT_ID})."
        fi
    fi

    if [ -z "${EXPERIMENT_ID}" ]; then
        EXPERIMENT_ID="0"
        echo "INFO: Could not resolve experiment, using Default (ID=0)."
    else
        echo "INFO: Using experiment '${EXPERIMENT_NAME}' (ID=${EXPERIMENT_ID})."
    fi
    echo ""
fi

# ── Generate unique session tag ─────────────────────────────────────────────
SESSION_TAG="$(date +%Y%m%d-%H%M%S)-$(uuidgen | cut -c1-8)"

# ── Build run name ──────────────────────────────────────────────────────────
if [ -n "${RUN_NAME}" ]; then
    DISPLAY_RUN_NAME="${RUN_NAME}"
else
    DISPLAY_RUN_NAME="${AGENT_COMMAND}-session-${SESSION_TAG}"
fi

# ── Standard OTEL: works with any agent that supports OpenTelemetry ─────────
export OTEL_TRACES_EXPORTER=otlp
export OTEL_METRICS_EXPORTER=otlp
export OTEL_LOGS_EXPORTER=otlp
export OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf
export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT="${MLFLOW_URL}/v1/traces"
export OTEL_EXPORTER_OTLP_TRACES_HEADERS="x-mlflow-experiment-id=${EXPERIMENT_ID}"
export OTEL_EXPORTER_OTLP_ENDPOINT="${MLFLOW_URL}"
export OTEL_SERVICE_NAME="${AGENT_COMMAND}"
RESOURCE_ATTRS="user.identifier=${USER_ID},custom.session_tag=${SESSION_TAG}"
if [ -n "${TRIAL_ID}" ]; then
    RESOURCE_ATTRS="${RESOURCE_ATTRS},custom.trial_id=${TRIAL_ID}"
fi
export OTEL_RESOURCE_ATTRIBUTES="${RESOURCE_ATTRS}"
export OTEL_EXPORTER_OTLP_METRICS_TEMPORALITY_PREFERENCE=cumulative
export OTEL_TRACES_EXPORT_INTERVAL=5000
export OTEL_LOGS_EXPORT_INTERVAL=5000
export OTEL_METRIC_EXPORT_INTERVAL=15000

# ── Agent-specific OTEL vars (only set when relevant) ──────────────────────
AGENT_BASE=$(echo "${AGENT_COMMAND}" | awk '{print $1}')
if [ "${AGENT_BASE}" = "claude" ]; then
    export CLAUDE_CODE_ENABLE_TELEMETRY=1
    export CLAUDE_CODE_ENHANCED_TELEMETRY_BETA=1
    export OTEL_METRICS_INCLUDE_SESSION_ID=true
    export OTEL_METRICS_INCLUDE_ACCOUNT_UUID=true
    export OTEL_METRICS_INCLUDE_VERSION=true
    export OTEL_LOG_USER_PROMPTS=1
    export OTEL_LOG_TOOL_DETAILS=1
    export OTEL_LOG_TOOL_CONTENT=1
    if [ "${VERBOSE}" -eq 1 ]; then
        export OTEL_LOG_RAW_API_BODIES=1
        echo "INFO: Verbose mode ON - raw API request/response bodies will be traced."
    fi
fi

# ── MLflow tracking URI (needed for post-session upload) ─────────────────────
export MLFLOW_TRACKING_URI="${MLFLOW_URL}"

# ── Summary ──────────────────────────────────────────────────────────────────
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║           Agent Session — MLflow Tracing Enabled           ║"
echo "╠══════════════════════════════════════════════════════════════╣"
echo "║  Agent Command  : ${AGENT_COMMAND}"
echo "║  User ID        : ${USER_ID}"
echo "║  Run Name       : ${DISPLAY_RUN_NAME}"
echo "║  Session Tag    : ${SESSION_TAG}"
echo "║  MLflow URL     : ${MLFLOW_URL}"
echo "║  Experiment ID  : ${EXPERIMENT_ID}"
echo "║  Captures       : prompts, tool I/O, commands, file paths"
echo "║  Raw API bodies : $([ "${VERBOSE}" -eq 1 ] && echo 'ON' || echo 'OFF (use --verbose)')"
echo "║  Artifacts      : uploaded to MLflow on session end"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""
echo "Traces: ${MLFLOW_URL}/#/experiments/${EXPERIMENT_ID}"
echo ""

# ── Export TRIAL_ID for Claude Code SessionEnd hook ───────────────────────────
export TRIAL_ID

# ── Launch agent ──────────────────────────────────────────────────────────────
${AGENT_COMMAND} "$@"
AGENT_EXIT=$?

echo ""
echo "Session ended."
# session_id is written by .claude/hooks/log-session-id.sh via SessionEnd hook

if [ -f "${SCRIPT_DIR}/upload_artifacts.py" ] && [ "${AGENT_BASE}" = "claude" ]; then
    echo "Uploading artifacts to MLflow..."
    ENCODED_PROJECT=$(echo "${PROJECT_DIR}" | sed 's|^/|-|; s|/|-|g')
    TRANSCRIPT_DIR="${HOME}/.claude/projects/${ENCODED_PROJECT}"

    "${PYTHON3}" "${SCRIPT_DIR}/upload_artifacts.py" \
        --transcript-dir "${TRANSCRIPT_DIR}" \
        --tracking-uri "${MLFLOW_URL}" \
        --experiment-id "${EXPERIMENT_ID}" \
        --session-tag "${SESSION_TAG}" \
        --user-id "${USER_ID}" \
        --run-name "${DISPLAY_RUN_NAME}" \
        --project-root "${PROJECT_DIR}" || true
fi

exit ${AGENT_EXIT}
