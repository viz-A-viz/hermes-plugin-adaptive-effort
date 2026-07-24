# Adaptive Effort Plugin for Hermes Agent

Automatically adjusts reasoning effort **per message** based on task complexity.
Simple questions get fast/cheap responses; complex tasks get full reasoning power.

## How It Works

1. Each incoming user message is scored for complexity
2. The score maps to one of three tiers: **low**, **high**, or **max**
3. The corresponding reasoning parameter is injected into the API request,
   overriding the session-level default for that one turn only

## Quick Start

### Option A — bge-m3 (Default, Recommended)

```bash
# 1. Install plugin
hermes plugins install viz-A-viz/hermes-plugin-adaptive-effort --enable

# 2. Run the install script — checks Ollama, pulls bge-m3 model
cd ~/.hermes/plugins/adaptive-effort
./install.sh

# 3. Restart Hermes
hermes gateway restart
```

**What this does:** Checks for Ollama, pulls the `bge-m3` embedding model
(~568MB), and verifies it's responsive. The model runs locally — no API calls,
no network on every request.

If Ollama is not installed, the script tells you how to get it:
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

### Option B — MiniLM (Lite, Good Accuracy)

```bash
# 1. Install plugin
hermes plugins install viz-A-viz/hermes-plugin-adaptive-effort --enable

# 2. Install Python dependencies
cd ~/.hermes/plugins/adaptive-effort
./install.sh --minilm

# 3. Restart Hermes
hermes gateway restart
```

**What this does:** Installs `sentence-transformers` + `numpy` via pip. The
MiniLM model (~120MB) auto-downloads from HuggingFace Hub on the first request.

### Option C — Heuristic Only (Zero Dependencies)

```bash
# Just install and restart — nothing else needed
hermes plugins install viz-A-viz/hermes-plugin-adaptive-effort --enable
hermes gateway restart
```

Works immediately. Pure-Python scorer, instant (<1ms).

## Backends (Auto-Detected)

The plugin tries backends in priority order and uses the first one available:

### 1. bge-m3 via Ollama (Default, Recommended)

Best accuracy. Zero Python dependencies — uses Ollama's HTTP API.

**Prerequisites:**
```bash
# Install Ollama and pull the model
ollama pull bge-m3
```

- 1024-dim embeddings, best class separation
- ~50ms per prediction on Raspberry Pi 5
- ~1.1GB RAM for the model
- The model must be pulled separately — this plugin only ships the
  reference embeddings (337KB), not the model itself

### 2. MiniLM via sentence-transformers (Lite Mode)

Good accuracy. Falls back here if Ollama/bge-m3 is not available.

**Prerequisites:**
```bash
pip install sentence-transformers numpy
```

- 384-dim embeddings, good accuracy
- Model (~120MB) auto-downloads from HuggingFace Hub on first use
- ~60-200ms per prediction on Raspberry Pi 5
- ~500MB RAM

Force this backend with: `ADAPTIVE_EFFORT_BACKEND=minilm`

### 3. Heuristic Scorer (Fallback)

Always available. Pure Python, zero dependencies.

- 7-dimension complexity analysis (code presence, reasoning markers, etc.)
- Instant (<1ms)
- Zero RAM overhead
- Good enough for most use cases

Force this backend with: `ADAPTIVE_EFFORT_BACKEND=heuristic`

### Backend Comparison

| Backend | Accuracy | Latency (Pi 5) | RAM | Dependencies |
|---|---|---|---|---|
| **bge-m3** | Best | ~50ms | ~1.1GB | Ollama + `ollama pull bge-m3` |
| **MiniLM** | Good | ~60-200ms | ~500MB | `pip install sentence-transformers` |
| **Heuristic** | Baseline | <1ms | 0 | None |

### Manual Backend Override

Set an environment variable to force a specific backend:

```bash
# In ~/.hermes/.env or your shell profile
ADAPTIVE_EFFORT_BACKEND=bge_m3    # force bge-m3
ADAPTIVE_EFFORT_BACKEND=minilm    # force MiniLM
ADAPTIVE_EFFORT_BACKEND=heuristic # force heuristic only
```

If unset, the plugin auto-detects (recommended).

## Supported Models

| Model Family | Low Effort | High Effort | Max Effort |
|---|---|---|---|
| **Kimi K3** | thinking off | `reasoning_effort: high` | `reasoning_effort: max` |
| **GLM-5.2** | thinking off | `reasoning_effort: high` | `reasoning_effort: max` |
| **GLM-4.5+** | thinking off | thinking on | thinking on |
| **OpenAI GPT-5+** | `reasoning_effort: minimal` | `reasoning_effort: medium` | `reasoning_effort: high` |
| **DeepSeek V4** | thinking off | `reasoning_effort: high` | `reasoning_effort: max` |
| **Grok 4+** | `reasoning.effort: low` | `reasoning.effort: high` | `reasoning.effort: high` |
| **Gemini 2.5** | `thinkingBudget: 128` | `thinkingBudget: 8192` | `thinkingBudget: 24576` |
| **Gemini 3+** | `thinkingLevel: low` | `thinkingLevel: medium` | `thinkingLevel: high` |
| **Qwen 3+** | `enable_thinking: false` | `enable_thinking: true` | `enable_thinking: true` |

Don't see your model? The plugin silently skips unsupported models — no errors,
no interference. Add support by editing `_model_family()` in `__init__.py`.

## How It Decides

### Embedding Backend (bge-m3 / MiniLM)

Compares the incoming message against 90 pre-encoded reference texts across three
complexity tiers (low/high/max). Uses cosine similarity with top-K aggregation
and a margin check for ambiguous cases.

### Heuristic Backend

Scores on 7 dimensions:

| Dimension | What it looks for | Score impact |
|---|---|---|
| Token count | Very short (<15 words) vs long (>150) | -0.05 to +0.15 |
| Code presence | Keywords, code blocks, file paths | +0.05 to +0.25 |
| Reasoning markers | "analyze", "compare", "step by step", "debug" | +0.10 to +0.30 |
| Technical terms | API, docker, git, database, architecture | +0.08 to +0.15 |
| Simple indicators | Greetings, "what is", "thanks" | -0.05 to -0.20 |
| Multi-step patterns | "first...then", numbered steps | +0.08 to +0.15 |
| Complex task verbs | "implement", "create", "deploy", "migrate" | +0.15 to +0.30 |

**Bilingual** — keyword lists include both English and Russian phrases.

Final score maps to effort tier:

| Score | Effort | Meaning |
|---|---|---|
| < 0.0 | `low` | Fast response, minimal/no reasoning tokens |
| 0.0 – 0.15 | `high` | Standard reasoning |
| > 0.15 | `max` | Full reasoning power |

## User Override

If you explicitly set a reasoning level via `/reasoning high` or
`agent.reasoning_effort` in config.yaml, the plugin **respects your choice**
and does not override for that session.

## Metrics

Every routing decision is logged to `~/.hermes/logs/adaptive-effort.jsonl`.

```bash
python3 ~/.hermes/plugins/adaptive-effort/analyze_metrics.py           # summary
python3 ~/.hermes/plugins/adaptive-effort/analyze_metrics.py --dist     # distribution
python3 ~/.hermes/plugins/adaptive-effort/analyze_metrics.py --last 20  # recent
python3 ~/.hermes/plugins/adaptive-effort/analyze_metrics.py --effort max  # filter
```

## Troubleshooting

**Plugin not working after install?**
- Restart Hermes (gateway: `/restart`, CLI: relaunch). Plugins load at startup.
- Check it's enabled: `hermes plugins list`
- Check logs: `grep adaptive-effort ~/.hermes/logs/gateway.log`

**bge-m3 not detected?**
- Verify Ollama is running: `ollama list` (should show `bge-m3`)
- Check the model is pulled: `ollama pull bge-m3`
- The first request may take 10-15s (cold model load). Subsequent requests are fast.
- If Ollama is not available, the plugin falls back to MiniLM or heuristic.

**Embedding classifier not loading?**
- Check logs for the backend selection message
- The plugin falls back silently to heuristic if no embedding backend is available

**Want to disable for a specific model?**
Edit `_model_family()` in `__init__.py` and remove the family entry.

## License

MIT
