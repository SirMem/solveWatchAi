#!/usr/bin/env bash
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  SolveWatch AI — macOS/Linux start script
#  Installs deps, sets up Ollama, then starts Node + Python + Electron.
#
#  macOS (Apple Silicon): uses MLX Whisper (GPU-accelerated, fastest)
#  macOS (Intel) / Linux: uses openai-whisper (CPU)
#  Windows: use start.bat or start.ps1 instead
#
#  Usage:
#    ./start.sh              # uses whisper model from config, default: small
#    ./start.sh --newlogs    # clear all logs and start fresh
#    ./start.sh --debug      # enable DEBUG log level for Python transcriber
#    ./start.sh --newlogs --debug  # combine flags freely
#    ./start.sh --setup      # first-time setup (installs everything, then starts)
#    ./start.sh --setup-only # install deps only, don't start services
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ── Load .env (single source of truth for all three services) ─────────────────
# Safely parse .env: strips comments, blank lines, and exports each KEY=VALUE
# without running unquoted values (e.g. "backend engineer") as shell commands.
load_env() {
  local file="$1"
  while IFS= read -r line || [ -n "$line" ]; do
    # skip blank lines and comments
    [[ "$line" =~ ^[[:space:]]*$ || "$line" =~ ^[[:space:]]*# ]] && continue
    # strip leading/trailing whitespace
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    # must look like KEY=... (no spaces before =)
    [[ "$line" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] || continue
    local key="${line%%=*}"
    local val="${line#*=}"
    # strip surrounding quotes from value if present
    if [[ "$val" =~ ^\"(.*)\"$ || "$val" =~ ^\'(.*)\'$ ]]; then
      val="${BASH_REMATCH[1]}"
    fi
    export "$key=$val"
  done < "$file"
}

if [ -f "$SCRIPT_DIR/.env" ]; then
  load_env "$SCRIPT_DIR/.env"
elif [ -f "$SCRIPT_DIR/.env.example" ]; then
  echo "[start] .env not found — copying from .env.example. Edit it before starting."
  cp "$SCRIPT_DIR/.env.example" "$SCRIPT_DIR/.env"
  load_env "$SCRIPT_DIR/.env"
fi

# ── Migrate api-keys.json → .env (one-time, for existing installs) ─────────────
if [ -f "$SCRIPT_DIR/config/api-keys.json" ] && [ ! -f "$SCRIPT_DIR/config/.migrated" ]; then
  echo "[start] Detected legacy config/api-keys.json — migrating values to .env..."
  python3 - "$SCRIPT_DIR" <<'PYEOF'
import json, sys, pathlib, re
root = pathlib.Path(sys.argv[1])
env_path = root / '.env'
json_path = root / 'config' / 'api-keys.json'
try:
    cfg = json.loads(json_path.read_text())
except Exception as e:
    print(f"  [warn] Could not read api-keys.json: {e}")
    sys.exit(0)
content = env_path.read_text() if env_path.exists() else ''
def set_key(c, key, val):
    if val is None or val == '': return c
    r = re.compile(f'^{key}=.*$', re.M)
    v = str(val)
    return r.sub(f'{key}={v}', c) if r.search(c) else c + f'\n{key}={v}'
keys_map = {
    'keys.openai':  'OPENAI_API_KEY',  'keys.grok':   'GROQ_API_KEY',
    'keys.gemini':  'GEMINI_API_KEY',  'keys.claude': 'ANTHROPIC_API_KEY',
    'ollama_model': 'OLLAMA_MODEL',    'stt_model':   'STT_MODEL',
    'answer_mode':  'ANSWER_MODE',     'hud_opacity':  'HUD_OPACITY',
    'screenshots_path': 'SCREENSHOTS_PATH', 'interview_role': 'INTERVIEW_ROLE',
    'speaker_id_threshold': 'SPEAKER_ID_THRESHOLD',
    'speaker_id_enabled': 'SPEAKER_ID_ENABLED',
    'deepgram_api_key': 'DEEPGRAM_API_KEY',
    'deepgram_enabled': 'DEEPGRAM_ENABLED',
}
for dot_key, env_key in keys_map.items():
    parts = dot_key.split('.')
    val = cfg
    for p in parts:
        if isinstance(val, dict): val = val.get(p)
        else: val = None; break
    if val is not None:
        content = set_key(content, env_key, str(val).lower() if isinstance(val, bool) else val)
env_path.write_text(content)
print(f"  [ok] Values migrated to .env")
PYEOF
  # Mark as migrated and back up the old file
  touch "$SCRIPT_DIR/config/.migrated"
  mv "$SCRIPT_DIR/config/api-keys.json" "$SCRIPT_DIR/config/api-keys.json.backup" 2>/dev/null || true
  echo "[start] config/api-keys.json backed up to api-keys.json.backup"
  # Reload .env with migrated values
  load_env "$SCRIPT_DIR/.env"
fi

NODE_PORT="${PORT:-4000}"
PIDS=()
OLLAMA_STARTED=false   # true only when this script launched ollama

# ── Parse args ────────────────────────────────────────────────────────────────
DO_SETUP=false
SETUP_ONLY=false
NEW_LOGS=false
DEBUG_MODE=false
TELEMETRY_DEBUG_MODE=false
for arg in "$@"; do
  case "$arg" in
    --setup)      DO_SETUP=true ;;
    --setup-only) DO_SETUP=true; SETUP_ONLY=true ;;
    --newlogs|-newlogs) NEW_LOGS=true ;;
    --debug|-debug) DEBUG_MODE=true ;;
    --telemetry-debug) TELEMETRY_DEBUG_MODE=true ;;
  esac
done

# ── Colours ───────────────────────────────────────────────────────────────────
RED=$'\033[0;31m'; GREEN=$'\033[0;32m'; YELLOW=$'\033[1;33m'
CYAN=$'\033[0;36m'; BLUE=$'\033[0;34m'; BOLD=$'\033[1m'; RESET=$'\033[0m'
DIM=$'\033[2m'

log()     { echo -e "${CYAN}[start]${RESET} $*"; }
ok()      { echo -e "${GREEN}[  ok ]${RESET} $*"; }
warn()    { echo -e "${YELLOW}[ warn]${RESET} $*"; }
info()    { echo -e "${BLUE}[ info]${RESET} $*"; }
die()     { echo -e "${RED}[error]${RESET} $*" >&2; exit 1; }
section() { echo -e "\n${BOLD}  $*${RESET}"; }

# ── Cleanup on exit ───────────────────────────────────────────────────────────
cleanup() {
  echo ""
  log "Shutting down all services..."
  for pid in "${PIDS[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
  # Stop Ollama server if this script started it
  if $OLLAMA_STARTED; then
    log "Stopping Ollama server..."
    pkill -x ollama 2>/dev/null || true
  fi
  sleep 1
  for pid in "${PIDS[@]}"; do
    kill -9 "$pid" 2>/dev/null || true
  done
  if $OLLAMA_STARTED; then
    pkill -9 -x ollama 2>/dev/null || true
  fi
  ok "All services stopped."
}
trap cleanup EXIT INT TERM

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  SETUP SECTION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
if $DO_SETUP; then

  echo ""
  echo -e "${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"
  echo -e "${BOLD}  SolveWatch AI — First-Time Setup${RESET}"
  echo -e "${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"

  # ── OS check ─────────────────────────────────────────────────────────────────
  if [[ "$OSTYPE" == "msys"* ]] || [[ "$OSTYPE" == "cygwin"* ]] || [[ "$OSTYPE" == "win"* ]]; then
    die "Windows detected. Use start.bat or start.ps1 instead of start.sh."
  fi
  IS_APPLE_SILICON=false
  if [[ "$OSTYPE" == "darwin"* ]] && [[ "$(uname -m)" == "arm64" ]]; then
    IS_APPLE_SILICON=true
    info "Apple Silicon detected — will use MLX Whisper (GPU-accelerated)."
  elif [[ "$OSTYPE" == "darwin"* ]]; then
    warn "Intel Mac detected — will use openai-whisper (CPU). MLX is not available."
  else
    warn "Linux detected — will use openai-whisper (CPU). MLX is not available."
  fi

  # ── Homebrew ─────────────────────────────────────────────────────────────────
  section "1/6  Homebrew"
  if command -v brew >/dev/null 2>&1; then
    ok "Homebrew already installed."
  else
    log "Installing Homebrew..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    # Add brew to PATH for the rest of the script
    if [[ -f /opt/homebrew/bin/brew ]]; then
      eval "$(/opt/homebrew/bin/brew shellenv)"
    fi
    ok "Homebrew installed."
  fi

  # ── Node.js ──────────────────────────────────────────────────────────────────
  section "2/6  Node.js"
  if command -v node >/dev/null 2>&1; then
    ok "Node.js $(node --version) already installed."
  else
    log "Installing Node.js via Homebrew..."
    brew install node
    ok "Node.js installed."
  fi

  # ── Python 3 ─────────────────────────────────────────────────────────────────
  section "3/6  Python 3"
  if command -v python3 >/dev/null 2>&1; then
    ok "Python $(python3 --version) already installed."
  else
    log "Installing Python 3 via Homebrew..."
    brew install python3
    ok "Python 3 installed."
  fi

  # ── Ollama ───────────────────────────────────────────────────────────────────
  section "4/6  Ollama (local LLM)"
  if command -v ollama >/dev/null 2>&1; then
    ok "Ollama already installed ($(ollama --version 2>/dev/null || echo 'version unknown'))."
  else
    log "Installing Ollama via Homebrew..."
    brew install ollama
    ok "Ollama installed."
  fi

  # Start ollama serve in background (idempotent — already running is fine)
  log "Starting Ollama server..."
  ollama serve >/dev/null 2>&1 &
  OLLAMA_SERVE_PID=$!
  # Give it a few seconds to start up
  sleep 3

  # Determine which ollama model to pull from .env (default: llama3.2:1b)
  OLLAMA_MODEL="${OLLAMA_MODEL:-llama3.2:1b}"

  log "Pulling Ollama model: ${BOLD}$OLLAMA_MODEL${RESET} (this may take a few minutes on first run)..."
  if ollama pull "$OLLAMA_MODEL"; then
    ok "Model $OLLAMA_MODEL ready."
  else
    warn "Could not pull $OLLAMA_MODEL. Classifier will fall back to remote providers."
  fi

  # Also pull llama3.2:3b if 1b is the default (optional, skip if already pulled)
  if [[ "$OLLAMA_MODEL" == "llama3.2:1b" ]]; then
    info "Tip: run ${BOLD}ollama pull llama3.2:3b${RESET} for a more accurate (but slower) classifier."
  fi

  # Kill the background ollama serve we started — services section will restart it properly
  kill "$OLLAMA_SERVE_PID" 2>/dev/null || true
  sleep 1

  # ── npm install ───────────────────────────────────────────────────────────────
  section "5/6  Node.js dependencies"
  log "Running npm install..."
  npm install --silent
  ok "Node.js packages installed."

  # ── Python venv + requirements ────────────────────────────────────────────────
  section "6/6  Python transcriber dependencies"
  TRANSCRIBER_DIR="$SCRIPT_DIR/transcriber"
  if [ ! -d "$TRANSCRIBER_DIR/venv" ]; then
    log "Creating Python virtual environment..."
    python3 -m venv "$TRANSCRIBER_DIR/venv"
  fi
  # Apple Silicon → requirements.txt (includes MLX)
  # Intel Mac / Linux → requirements-windows.txt (openai-whisper, no MLX)
  if $IS_APPLE_SILICON; then
    REQ_FILE="$TRANSCRIBER_DIR/requirements.txt"
  else
    REQ_FILE="$TRANSCRIBER_DIR/requirements-windows.txt"
  fi
  log "Installing/updating Python dependencies ($REQ_FILE)..."
  "$TRANSCRIBER_DIR/venv/bin/pip" install -q --upgrade pip
  "$TRANSCRIBER_DIR/venv/bin/pip" install -q -r "$REQ_FILE"
  ok "Python venv ready."

  # ── Config reminder ───────────────────────────────────────────────────────────
  echo ""
  echo -e "${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"
  echo -e "${BOLD}  Setup complete!${RESET}"
  echo ""
  echo -e "  ${BOLD}Next steps:${RESET}"
  echo ""
  echo -e "  1. Add your API keys:"
  echo -e "     ${DIM}Edit ${BOLD}.env${RESET}${DIM} in the project root (copy from .env.example)${RESET}"
  echo -e "     ${DIM}Or open the settings page at ${BOLD}http://localhost:$NODE_PORT/settings${RESET}${DIM} after starting${RESET}"
  echo ""
  echo -e "  2. Keys you may need (need at least one):"
  echo -e "     ${YELLOW}OpenAI${RESET}   → https://platform.openai.com/api-keys"
  echo -e "     ${YELLOW}Grok${RESET}     → https://console.groq.com/keys"
  echo -e "     ${YELLOW}Gemini${RESET}   → https://aistudio.google.com/app/apikey"
  echo -e "     ${YELLOW}Claude${RESET}   → https://console.anthropic.com/settings/api-keys"
  echo ""
  echo -e "  3. Ollama (free, local — ${GREEN}already installed${RESET})"
  echo -e "     Default classifier model: ${BOLD}$OLLAMA_MODEL${RESET}"
  echo -e "     To install additional models:"
  echo -e "       ${DIM}ollama pull llama3.2:1b   # fast, 1.3 GB${RESET}"
  echo -e "       ${DIM}ollama pull llama3.2:3b   # accurate, 2 GB${RESET}"
  echo -e "       ${DIM}ollama pull llama3.1:8b   # best quality, 5 GB${RESET}"
  echo ""
  echo -e "  4. Start the app:"
  echo -e "     ${BOLD}./start.sh${RESET}"
  echo -e ""
  echo -e "  5. Open settings in browser:"
  echo -e "     ${BOLD}http://localhost:$NODE_PORT/settings${RESET}"
  echo -e ""
  echo -e "  6. Toggle HUD overlay: ${BOLD}Cmd+Shift+H${RESET}"
  echo -e "${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"
  echo ""

  $SETUP_ONLY && exit 0
fi

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  RUNTIME SECTION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# ── Read audio device from .env ───────────────────────────────────────────────
# AUDIO_INPUT_DEVICE is set by sourcing .env above (empty = default mic)
AUDIO_INPUT_DEVICE="${AUDIO_INPUT_DEVICE:-}"

# ── Preflight ─────────────────────────────────────────────────────────────────
command -v node    >/dev/null 2>&1 || die "node not found. Run: ./start.sh --setup"
command -v npm     >/dev/null 2>&1 || die "npm not found.  Run: ./start.sh --setup"
command -v python3 >/dev/null 2>&1 || die "python3 not found. Run: ./start.sh --setup"

if [ ! -f "$SCRIPT_DIR/node_modules/.bin/electron" ]; then
  warn "node_modules missing. Running npm install..."
  npm install --silent
fi

# ── Ollama ────────────────────────────────────────────────────────────────────
if command -v ollama >/dev/null 2>&1; then
  if ! pgrep -x ollama >/dev/null 2>&1; then
    log "Starting Ollama server in background..."
    ollama serve >/dev/null 2>&1 &
    OLLAMA_PID=$!
    PIDS+=("$OLLAMA_PID")
    OLLAMA_STARTED=true
    sleep 2
    ok "Ollama server started (PID $OLLAMA_PID)."
  else
    ok "Ollama server already running (not managed by this script)."
  fi
else
  warn "Ollama not installed — local LLM classifier unavailable. Run: ./start.sh --setup"
fi

# ── Read whisper model from .env ─────────────────────────────────────────────
WHISPER_MODEL="${STT_MODEL:-small}"

# Ensure logs/ exists — telemetry fallback files are written here when OTel is off.
mkdir -p "$SCRIPT_DIR/logs"

echo ""
echo -e "${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"
echo -e "${BOLD}  SolveWatch AI — starting services${RESET}"
echo -e "${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"
echo ""

# ── Wait-for-port helper ──────────────────────────────────────────────────────
wait_for_port() {
  local port=$1 label=$2 max_wait=30 elapsed=0
  log "Waiting for $label on port $port..."
  while ! nc -z 127.0.0.1 "$port" 2>/dev/null; do
    sleep 1; elapsed=$((elapsed + 1))
    if [ "$elapsed" -ge "$max_wait" ]; then
      die "$label did not start within ${max_wait}s. Check logs: $3"
    fi
  done
  ok "$label is up."
}

# ── 1. Node.js backend ────────────────────────────────────────────────────────
log "Starting Node.js backend (port $NODE_PORT)..."
_NODE_TDBG="0"; $TELEMETRY_DEBUG_MODE && _NODE_TDBG="1"
TELEMETRY_DEBUG="$_NODE_TDBG" node src/server.js >/dev/null 2>&1 &
NODE_PID=$!
PIDS+=("$NODE_PID")
wait_for_port "$NODE_PORT" "Node.js backend" "logs/app.jsonl"

# ── 2. Python transcriber ─────────────────────────────────────────────────────
TRANSCRIBER_DIR="$SCRIPT_DIR/transcriber"
[ -d "$TRANSCRIBER_DIR" ] || die "transcriber/ directory not found."

# Choose requirements file based on platform
_IS_APPLE_SILICON=false
if [[ "$(uname)" == "Darwin" ]] && [[ "$(uname -m)" == "arm64" ]]; then
  _IS_APPLE_SILICON=true
fi
if $_IS_APPLE_SILICON; then
  _REQ_FILE="$TRANSCRIBER_DIR/requirements.txt"
  _WHISPER_BACKEND="mlx"
else
  _REQ_FILE="$TRANSCRIBER_DIR/requirements-windows.txt"
  _WHISPER_BACKEND="local"
fi

if [ ! -d "$TRANSCRIBER_DIR/venv" ]; then
  log "Creating Python virtual environment (first time)..."
  python3 -m venv "$TRANSCRIBER_DIR/venv"
  "$TRANSCRIBER_DIR/venv/bin/pip" install -q --upgrade pip
  "$TRANSCRIBER_DIR/venv/bin/pip" install -q -r "$_REQ_FILE"
  ok "Python venv ready."
else
  "$TRANSCRIBER_DIR/venv/bin/pip" install -q -r "$_REQ_FILE"
fi

log "Starting Python transcriber (model: $WHISPER_MODEL, backend: $_WHISPER_BACKEND)..."
PYTHON_LOG_LEVEL="INFO"
$DEBUG_MODE && PYTHON_LOG_LEVEL="DEBUG"
_TDBG_VAL="0"
$TELEMETRY_DEBUG_MODE && _TDBG_VAL="1"
WHISPER_MODEL="$WHISPER_MODEL" WHISPER_BACKEND="$_WHISPER_BACKEND" \
  AUDIO_INPUT_DEVICE="${AUDIO_INPUT_DEVICE:-}" LOG_LEVEL="$PYTHON_LOG_LEVEL" \
  "$TRANSCRIBER_DIR/venv/bin/python" "$TRANSCRIBER_DIR/main.py" \
  > >(sed "s/^/${YELLOW}[transcriber]${RESET} /") 2>&1 &
PYTHON_PID=$!
PIDS+=("$PYTHON_PID")
ok "Python transcriber started (PID $PYTHON_PID)."

# ── 3. Electron HUD ───────────────────────────────────────────────────────────
log "Starting Electron HUD..."
"$SCRIPT_DIR/node_modules/.bin/electron" electron/main.js >/dev/null 2>&1 &
ELECTRON_PID=$!
PIDS+=("$ELECTRON_PID")
ok "Electron HUD started (PID $ELECTRON_PID)."

# ── Status summary ────────────────────────────────────────────────────────────
echo ""
echo -e "${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"
echo -e "  ${GREEN}All services running${RESET}"
echo -e ""
echo -e "  ${BOLD}Services:${RESET}"
echo -e "  Node.js      → PID $NODE_PID"
echo -e "  Transcriber  → PID $PYTHON_PID"
echo -e "  Electron HUD → PID $ELECTRON_PID"
echo -e ""
echo -e "  ${BOLD}Logs:${RESET}"
echo -e "  Telemetry (OTel) → ${DIM}Grafana Cloud (telemetry block in .env)${RESET}"
echo -e "  Fallback (local) → ${DIM}logs/telemetry_node.jsonl + logs/telemetry_python.jsonl${RESET}"
echo -e ""
echo -e "  ${BOLD}Quick links:${RESET}"
echo -e "  Settings page   → ${CYAN}http://localhost:$NODE_PORT/settings${RESET}"
echo -e "  Toggle HUD      → ${BOLD}Cmd+Shift+H${RESET}"
echo -e "  Stop everything → ${BOLD}Ctrl+C${RESET}"
echo -e ""
echo -e "  ${BOLD}STT model:${RESET} $WHISPER_MODEL"
echo -e "  ${BOLD}Log level:${RESET} $PYTHON_LOG_LEVEL"
$TELEMETRY_DEBUG_MODE && echo -e "  ${YELLOW}Telemetry debug:${RESET} ON"
echo -e "  ${BOLD}Behaviour:${RESET} Questions are classified and answered automatically"
echo -e "${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"
echo ""

wait "$NODE_PID" "$PYTHON_PID" "$ELECTRON_PID"
