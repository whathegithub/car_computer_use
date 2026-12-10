# GEMINI.md — Android Automotive (AAOS) Computer Use Harness

This file provides repository-specific architecture, invariants, and workflow commands for AI coding agents working in `car-computer-use`.

## 1. Project Overview

A 5-stage Python **Android Automotive (AAOS) Computer Use Harness** implementing the core harness mechanisms from the MiniMax Code paper (§3.4, §3.6, §4.1, §6.1):

| Stage | Directory | Responsibility |
| --- | --- | --- |
| **Stage 1** | `car_harness/driver/` | `DeviceDriver` protocol (`base.py`), real `ADBDriver` (`adb.py`), and 1280×720 offline `MockAAOSDriver` (`mock_aaos.py`) emitting verbose Android XML + PIL screenshots. |
| **Stage 2** | `car_harness/perception/` | `parse_uiautomator_xml` (`tree.py`) compresses raw Android XML into short-ref (`e1, e2...`) lines; `compute_semantic_diff` (`diff.py`) computes post-action `+`/`-`/`~` deltas and falls back to a full compact tree on major screen transitions. |
| **Stage 3** | `car_harness/actions/` | `execute_batch` (`batch.py`) runs multi-step action sequences and halts immediately on error or safety block; `ZoomRegistry` / `crop_and_zoom` (`zoom.py`) crops & upscales unlabeled views (e.g., map canvases) and back-maps zoomed `(zx, zy)` coordinates to screen `(sx, sy)`. |
| **Stage 4** | `car_harness/safety/` | `PrefixFreezer` (`prefix.py`) locks system prompt + canonicalized tool schemas for KV-cache prefix reuse; `CarSafetyGate` (`gate.py`) intercepts high-risk automotive actions (vehicle actuation, ADAS, payments/irreversible actions). |
| **Stage 5** | `car_harness/agent/` & `car_harness/eval/` | Zero-dependency `OpenAICompatibleClient` (`llm.py`), `CarComputerUseHarness` (`harness.py`), 8 diagnostic AAOS tasks (`tasks.py`), and 5-preset ablation benchmark (`benchmark.py`). |

Entry point: `car_harness/cli.py` (`python3 -m car_harness.cli <doctor|inspect|eval|run|mcp>`) and `car_harness/mcp_server.py` (zero-dependency JSON-RPC 2.0 MCP stdio server for external Agent Harnesses).

## 2. Core Engineering Invariants

When modifying this codebase, preserve these invariants:

1. **Minimal Runtime Dependencies**: Keep the core package dependent only on the Python standard library + `Pillow`. Do not require `openai` or `pytest` for default execution (`urllib.request` and `unittest` are used by default).
2. **Driver Parity**: Both `ADBDriver` and `MockAAOSDriver` must conform to `DeviceDriver` (`screen_size`, `screencap`, `dump_ui_xml`, `tap`, `swipe`, `input_text`, `keyevent`). Any new driver capability must be added to both.
3. **Prefix Freeze Integrity (Stage 4)**: Never inject dynamic per-turn state (timestamps, turn counters, screen summaries, or reordered tool schemas) into the system prompt when `HarnessConfig.prefix_freeze=True`. Always append dynamic state as user/tool messages so KV-cache prefix hashes stay identical across turns.
4. **Car Safety Gate Integrity (Stage 4)**: Every tap/actuation path—including single `car_tap`, `zoom_id` taps, and steps inside `car_batch`—must pass through `CarSafetyGate.check_and_authorize` before invoking `driver.tap(...)`. Never bypass or silently approve high-risk categories (`VEHICLE_ACTUATION`, `ADAS_SAFETY`, `PAYMENT_IRREVERSIBLE`) without an explicit `confirm_fn` approval.
5. **Ablation Flag Discipline**: All 6 flags in `HarnessConfig` (`compact_tree`, `semantic_diff`, `batch_enabled`, `zoom_enabled`, `prefix_freeze`, `safety_gate`) must remain independently toggleable so Stage 5 ablation benchmarks stay valid.

## 3. Common Commands

Run from the repository root (`/Users/j/Downloads/ai/antigravity/car-computer-use`):

```bash
# Run all unit & integration tests
python3 -m unittest discover -s tests -v

# Run Stage 5 ablation benchmark (5 presets × 8 AAOS tasks)
python3 -m car_harness.cli eval

# Inspect compact UI tree compression (mock or live ADB)
python3 -m car_harness.cli inspect --backend mock
python3 -m car_harness.cli inspect --backend adb

# Check local ADB binary and connected AAOS devices
python3 -m car_harness.cli doctor

# Run as a standard MCP stdio server (for DeepSeek Harness / Antigravity / Claude Code / Cursor)
python3 -m car_harness.mcp_server --backend mock
python3 -m car_harness.cli mcp --backend adb

# Run an OpenAI-compatible model against Mock AAOS or live ADB
OPENAI_API_KEY=... OPENAI_BASE_URL=... OPENAI_MODEL=... \
  python3 -m car_harness.cli run "Set driver temp to 19C and fan speed to 5" --backend mock
```

## 4. Verification Checklist Before Committing

1. `python3 -m unittest discover -s tests -v` passes with 0 failures.
2. `python3 -m car_harness.cli eval` completes cleanly and `Full Harness` passes `8/8` tasks with significant token/turn reduction and KV-cache hit rate > 40% vs Baseline.
3. No temporary files, `.env` secrets, or `__pycache__` artifacts are staged (`git status`).
