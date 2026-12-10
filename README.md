# Android Automotive (AAOS) Computer Use Harness

A 5-stage Python implementation of an **Android Automotive (AAOS) Computer Use Harness**, inspired by the core harness engineering techniques in the MiniMax Code paper (§3.4, §3.6, §4.1, §6.1).

## Architecture (5 Stages)

| Stage | Module | Mechanism |
| --- | --- | --- |
| **Stage 1** | `car_harness/driver/` | Minimal controllable loop over `adb` (`screencap`, `uiautomator dump`, `input tap/swipe/text/keyevent`) + 1280×720 `MockAAOSDriver` for offline testing |
| **Stage 2** | `car_harness/perception/` | **Compact Accessibility Tree** (prunes layout boilerplate, assigns short refs `e1, e2...`) + **Semantic Diff** (automatic post-action added/removed/changed delta) |
| **Stage 3** | `car_harness/actions/` | **`car_batch`** (multi-step sequential execution, stop-on-error/safety-block) + **`car_zoom`** (region crop & upscale with coordinate back-mapping for unlabeled map/canvas views) |
| **Stage 4** | `car_harness/safety/` | **Prefix Freeze** (immutable system prompt + canonicalized tool schemas for high KV-Cache hit rate) + **Car Safety Gate** (intercepts vehicle actuation, ADAS, and payment actions) |
| **Stage 5** | `car_harness/eval/` | **8-task AAOS Diagnostic Slice & Ablation Benchmark** measuring Pass Rate, Turns, Prompt Tokens, and KV-Cache Hit Rate across feature toggles |

## Quick Start

```bash
# 1. Check local ADB / AAOS emulator status
python3 -m car_harness.cli doctor

# 2. Inspect compact UI tree compression on the built-in Mock AAOS head unit
python3 -m car_harness.cli inspect --backend mock

# ...on a different canvas size (default 1280x720; layout is scaled, not re-authored)
python3 -m car_harness.cli inspect --backend mock --width 1920 --height 1080

# 3. Run the Stage 5 ablation benchmark (5 presets × 8 AAOS tasks)
python3 -m car_harness.cli eval

# 4. Run unit & integration tests
python3 -m unittest discover -s tests -v
```

## Run with an OpenAI-Compatible Model (MiniMax / OpenAI / DeepSeek / Ollama)

```bash
export OPENAI_API_KEY="your-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"   # or MiniMax / DeepSeek / http://localhost:11434/v1
export OPENAI_MODEL="gpt-4o-mini"

# Against Mock AAOS simulator
python3 -m car_harness.cli run "Set driver temp to 19C and fan speed to 5" --backend mock

# Against a live AAOS Emulator or physical head unit via ADB
python3 -m car_harness.cli run "Navigate to Airport Terminal 2" --backend adb --interactive-confirm
```

## Connect to Any External Agent Harness via MCP (Recommended)

You can expose the Stage 1–4 car tools (`car_observe`, `car_tap`, `car_input_text`, `car_swipe`, `car_keyevent`, `car_batch`, `car_zoom` with inline PNG image return) as a **zero-dependency MCP stdio server** so any MCP-compatible outer Agent Harness (**DeepSeek Harness, Antigravity, Claude Code, Cursor, LangGraph**, etc.) can control the head unit directly:

```json
{
  "mcpServers": {
    "car-computer-use": {
      "command": "python3",
      "args": ["-m", "car_harness.mcp_server", "--backend", "mock"],
      "cwd": "/Users/j/Downloads/ai/antigravity/car-computer-use"
    }
  }
}
```

Switch `--backend mock` to `--backend adb` (and optionally `--serial <device>` / `--display-id <id>`) to control a live AAOS emulator or physical head unit.

## Connecting an AAOS Emulator (macOS)

1. Install Android Platform Tools (`adb`):
   ```bash
   brew install --cask android-platform-tools
   ```
2. In **Android Studio → Device Manager → Create Device → Automotive**, pick an **Automotive (1024p / 1280x720 landscape)** profile with an AAOS system image and boot the AVD.
3. Verify visibility:
   ```bash
   python3 -m car_harness.cli doctor
   python3 -m car_harness.cli inspect --backend adb
   ```
