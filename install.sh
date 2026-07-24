#!/usr/bin/env bash
# adaptive-effort — post-install setup script
#
# Usage:
#   ./install.sh              # bge-m3 (default, recommended)
#   ./install.sh --minilm     # MiniLM lite (sentence-transformers)
#   ./install.sh --heuristic  # nothing — heuristic only, zero deps
#
# After running, restart Hermes:
#   hermes gateway restart    # or relaunch CLI

set -euo pipefail

BOLD="\033[1m"
GREEN="\033[32m"
YELLOW="\033[33m"
RED="\033[31m"
RESET="\033[0m"

info()  { echo -e "${GREEN}✓${RESET} $1"; }
warn()  { echo -e "${YELLOW}!${RESET} $1"; }
error() { echo -e "${RED}✗${RESET} $1"; }

echo -e "${BOLD}adaptive-effort — post-install setup${RESET}"
echo ""

# ── Determine mode ──────────────────────────────────────────────────────────

MODE="${1:---bge-m3}"

# Check Python for pip installs
PYTHON_BIN=""
for py in python3 python; do
    if command -v "$py" &>/dev/null; then
        PYTHON_BIN="$py"
        break
    fi
done

# ── bge-m3 setup ────────────────────────────────────────────────────────────

setup_bgem3() {
    echo -e "${BOLD}Setting up bge-m3 (recommended backend)...${RESET}"

    # Check Ollama
    if ! command -v ollama &>/dev/null; then
        warn "Ollama is not installed."
        echo ""
        echo "  Install Ollama first:"
        echo "    curl -fsSL https://ollama.com/install.sh | sh"
        echo ""
        echo "  Then re-run: ./install.sh --bge-m3"
        echo ""
        echo "  Skipping bge-m3. The plugin will use MiniLM or heuristic instead."
        return 1
    fi
    info "Ollama found: $(ollama --version 2>/dev/null || echo 'installed')"

    # Pull bge-m3 model
    echo "Pulling bge-m3 model (~568MB)..."
    if ollama list 2>/dev/null | grep -q "bge-m3"; then
        info "bge-m3 already pulled"
    else
        ollama pull bge-m3
        info "bge-m3 pulled successfully"
    fi

    # Verify
    if curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
        info "Ollama is running and responsive"
    else
        warn "Ollama is not running. Start it with: ollama serve"
        echo "       The plugin will auto-detect it when ready."
    fi
}

# ── MiniLM setup ────────────────────────────────────────────────────────────

setup_minilm() {
    echo -e "${BOLD}Setting up MiniLM (lite backend)...${RESET}"

    if [[ -z "$PYTHON_BIN" ]]; then
        error "Python not found. Cannot install sentence-transformers."
        return 1
    fi

    echo "Installing sentence-transformers + numpy..."
    if pip install --user sentence-transformers numpy 2>/dev/null \
       || pip3 install --user sentence-transformers numpy 2>/dev/null; then
        info "Dependencies installed"
        echo ""
        echo "  MiniLM model (~120MB) will auto-download from HuggingFace Hub"
        echo "  on the first plugin request."
    else
        error "Failed to install dependencies."
        echo "  Try manually: pip install sentence-transformers numpy"
        return 1
    fi
}

# ── Run selected mode ───────────────────────────────────────────────────────

case "$MODE" in
    --bge-m3|"")
        setup_bgem3 || true
        ;;
    --minilm)
        setup_minilm || true
        ;;
    --heuristic)
        info "Heuristic mode — no dependencies needed"
        echo "  The plugin will use the pure-Python scorer out of the box."
        ;;
    *)
        error "Unknown option: $MODE"
        echo "Usage: ./install.sh [--minilm|--heuristic]"
        echo "  (default: bge-m3)"
        exit 1
        ;;
esac

# ── Summary ─────────────────────────────────────────────────────────────────

echo ""
echo -e "${BOLD}Setup complete!${RESET}"
echo ""
echo "  Restart Hermes to activate the plugin:"
echo "    hermes gateway restart   # gateway"
echo "    # or relaunch CLI"
echo ""
echo "  The plugin auto-detects the best backend on first request:"
echo "    1. bge-m3 (via Ollama)    — best accuracy"
echo "    2. MiniLM (via pip)       — good accuracy"
echo "    3. Heuristic              — always works"
