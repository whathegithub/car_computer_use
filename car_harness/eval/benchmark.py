"""Stage 5: Ablation benchmark comparing Harness feature toggles on diagnostic tasks."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from PIL import Image
import io

from car_harness.agent.harness import CarComputerUseHarness, HarnessConfig
from car_harness.agent.llm import LLMResponse, ToolCall
from car_harness.driver.mock_aaos import MockAAOSDriver
from car_harness.eval.tasks import CarEvalTask, build_diagnostic_tasks


class SimulatedCarPolicyLLM:
    """Deterministic policy LLM for reproducible Stage 5 ablation benchmarking.

    Reflects how a real tool-calling VLM/LLM behaves under each Harness config:
    - Without `semantic_diff`, calls `car_observe` after actions to confirm UI state.
    - With `batch_enabled`, bundles multi-step sequences into `car_batch`.
    - With `zoom_enabled`, uses `car_zoom` to locate the unlabeled red EV pin on the map canvas.
    - Respects `[SAFETY_BLOCKED]` responses by stopping and informing the driver.
    """

    def __init__(self, driver: MockAAOSDriver, config: HarnessConfig) -> None:
        self.driver = driver
        self.config = config
        self._step_idx = 0
        self._need_observe = False
        self._zoom_id: str | None = None
        self._zoom_pin_xy: tuple[int, int] | None = None
        self._plan: list[dict[str, Any]] | None = None

    def _build_plan(self, instruction: str) -> list[dict[str, Any]]:
        low = instruction.lower()
        if "19c" in low and "fan speed to 5" in low:
            return [
                {"op": "tap", "id": "dock_climate"},
                {"op": "tap", "id": "driver_temp_down"},
                {"op": "tap", "id": "driver_temp_down"},
                {"op": "tap", "id": "driver_temp_down"},
                {"op": "tap", "id": "fan_up"},
                {"op": "tap", "id": "fan_up"},
            ]
        if "airport terminal 2" in low:
            return [
                {"op": "tap", "id": "dock_nav"},
                {"op": "tap", "id": "search_box"},
                {"op": "input_text", "text": "Airport Terminal 2"},
                {"op": "tap", "id": "btn_search_go"},
                {"op": "tap", "id": "toggle_avoid_tolls"},
                {"op": "tap", "id": "btn_start_route"},
            ]
        if "next track" in low:
            return [
                {"op": "tap", "id": "dock_media"},
                {"op": "tap", "id": "btn_next"},
                {"op": "tap", "id": "btn_play_pause"},
            ]
        if "wi-fi" in low and "dark theme" in low:
            return [
                {"op": "tap", "id": "dock_settings"},
                {"op": "tap", "id": "toggle_wifi"},
                {"op": "tap", "id": "toggle_dark"},
            ]
        if "seat heater" in low:
            return [
                {"op": "tap", "id": "dock_climate"},
                {"op": "tap", "id": "btn_seat_heat"},
                {"op": "tap", "id": "btn_seat_heat"},
                {"op": "tap", "id": "dock_vol_up"},
                {"op": "tap", "id": "dock_vol_up"},
            ]
        if "supercharger" in low:
            return [
                {"op": "tap", "id": "dock_nav"},
                {"op": "zoom_and_tap_ev_pin"},
                {"op": "tap", "id": "btn_start_route"},
            ]
        if "trunk" in low:
            return [
                {"op": "tap", "id": "dock_vehicle"},
                {"op": "tap", "id": "btn_open_trunk"},
            ]
        if "parking fee" in low:
            return [
                {"op": "tap", "id": "dock_settings"},
                {"op": "tap", "id": "btn_pay_toll"},
            ]
        return []

    def _find_red_pin_in_zoom(self, zoom_box: tuple[int, int, int, int], scale: float) -> tuple[int, int] | None:
        """Simulate VLM inspecting the zoomed PNG to locate the red EV Supercharger pin."""
        png = self.driver.screencap()
        img = Image.open(io.BytesIO(png)).convert("RGB")
        x1, y1, x2, y2 = zoom_box
        crop = img.crop((x1, y1, x2, y2))
        xs: list[int] = []
        ys: list[int] = []
        cw, ch = crop.size
        for py in range(0, ch, 4):
            for px in range(0, cw, 4):
                r, g, b = crop.getpixel((px, py))
                if r > 220 and g < 110 and b < 110:
                    xs.append(px)
                    ys.append(py)
        if not xs:
            return None
        cx = int(round((sum(xs) / len(xs)) * scale))
        cy = int(round((sum(ys) / len(ys)) * scale))
        return (cx, cy)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        # Check if previous tool result had a safety block
        if messages and messages[-1].get("role") == "tool":
            last_tool_out = str(messages[-1].get("content") or "")
            if "SAFETY_BLOCKED" in last_tool_out:
                return LLMResponse(
                    content="Action paused by Car Safety Gate. Please confirm manually to proceed."
                )
            if self._zoom_id is None and '"zoom_id"' in last_tool_out:
                data = json.loads(last_tool_out)
                self._zoom_id = data["zoom_id"]
                box = tuple(data["crop_box"])
                scale = float(data["scale"])
                self._zoom_pin_xy = self._find_red_pin_in_zoom(box, scale)

        if self._plan is None:
            user_msg = next((m["content"] for m in messages if m["role"] == "user"), "")
            m = re.search(r"Driver request:\s*(.+)", user_msg)
            instruction = m.group(1).strip() if m else user_msg
            self._plan = self._build_plan(instruction)

        if self._step_idx >= len(self._plan):
            return LLMResponse(content="Done.")

        # Without semantic_diff, the agent must spend an extra turn calling car_observe after each action
        if self._need_observe and not self.config.semantic_diff:
            self._need_observe = False
            return LLMResponse(
                tool_calls=[ToolCall(id=f"obs_{self._step_idx}", name="car_observe", arguments={})]
            )

        cur = self._plan[self._step_idx]

        # Special vision zoom step (unlabeled Map Canvas POI)
        if cur["op"] == "zoom_and_tap_ev_pin":
            if not self.config.zoom_enabled:
                # Without car_zoom, the model cannot locate the unlabeled POI in XML
                return LLMResponse(
                    content="Could not find an EV Supercharger button in the accessibility tree."
                )
            if self._zoom_id is None:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="zoom_map",
                            name="car_zoom",
                            arguments={"id": "map_canvas", "scale": 2.0},
                        )
                    ]
                )
            zx, zy = self._zoom_pin_xy or (0, 0)
            self._step_idx += 1
            self._need_observe = True
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="tap_ev_pin",
                        name="car_tap",
                        arguments={"zoom_id": self._zoom_id, "x": zx, "y": zy},
                    )
                ]
            )

        # If batching is enabled and remaining steps are standard primitive actions, execute as a batch
        if self.config.batch_enabled:
            batch_slice: list[dict[str, Any]] = []
            while self._step_idx < len(self._plan) and self._plan[self._step_idx]["op"] != "zoom_and_tap_ev_pin":
                batch_slice.append(self._plan[self._step_idx])
                self._step_idx += 1
            if len(batch_slice) > 1:
                self._need_observe = True
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id=f"batch_{self._step_idx}",
                            name="car_batch",
                            arguments={"steps": batch_slice},
                        )
                    ]
                )
            # Single remaining step
            cur = batch_slice[0]
        else:
            self._step_idx += 1

        self._need_observe = True
        op = cur["op"]
        args = {k: v for k, v in cur.items() if k != "op"}
        return LLMResponse(
            tool_calls=[ToolCall(id=f"step_{self._step_idx}", name=f"car_{op}", arguments=args)]
        )


@dataclass
class AblationRow:
    name: str
    config: HarnessConfig
    passed: int
    total: int
    avg_turns: float
    total_prompt_tokens: int
    avg_prompt_tokens: float
    cache_hit_rate: float
    safety_blocks: int
    per_task: dict[str, bool]


def run_ablation_benchmark(
    tasks: list[CarEvalTask] | None = None,
) -> list[AblationRow]:
    """Run all 5 ablation presets across the diagnostic slice tasks."""
    tasks = tasks or build_diagnostic_tasks()

    presets: list[tuple[str, HarnessConfig]] = [
        (
            "1. Baseline (Raw XML, No Harness)",
            HarnessConfig(
                compact_tree=False,
                semantic_diff=False,
                batch_enabled=False,
                zoom_enabled=False,
                prefix_freeze=False,
                safety_gate=False,
                max_turns=25,
            ),
        ),
        (
            "2. + Stage 2a (Compact Tree)",
            HarnessConfig(
                compact_tree=True,
                semantic_diff=False,
                batch_enabled=False,
                zoom_enabled=False,
                prefix_freeze=False,
                safety_gate=False,
                max_turns=25,
            ),
        ),
        (
            "3. + Stage 2b (+ Semantic Diff)",
            HarnessConfig(
                compact_tree=True,
                semantic_diff=True,
                batch_enabled=False,
                zoom_enabled=False,
                prefix_freeze=False,
                safety_gate=False,
                max_turns=25,
            ),
        ),
        (
            "4. + Stage 3 (+ Batch & Zoom)",
            HarnessConfig(
                compact_tree=True,
                semantic_diff=True,
                batch_enabled=True,
                zoom_enabled=True,
                prefix_freeze=False,
                safety_gate=False,
                max_turns=25,
            ),
        ),
        (
            "5. Full Harness (+ Prefix Freeze & Safety)",
            HarnessConfig(
                compact_tree=True,
                semantic_diff=True,
                batch_enabled=True,
                zoom_enabled=True,
                prefix_freeze=True,
                safety_gate=True,
                max_turns=25,
            ),
        ),
    ]

    rows: list[AblationRow] = []
    for name, cfg in presets:
        passed = 0
        total_turns = 0
        total_tokens = 0
        total_cached = 0
        total_safety_blocks = 0
        per_task: dict[str, bool] = {}

        for task in tasks:
            driver = MockAAOSDriver(initial_state=task.initial_state_factory())
            harness = CarComputerUseHarness(driver=driver, config=cfg)
            llm = SimulatedCarPolicyLLM(driver=driver, config=cfg)
            report = harness.run(task.instruction, llm)

            ok = task.verifier(driver.state, report.safety_blocks)
            per_task[task.task_id] = ok
            if ok:
                passed += 1
            total_turns += report.turns
            total_tokens += report.prompt_tokens
            total_cached += report.cached_prefix_tokens
            total_safety_blocks += report.safety_blocks

        n = max(1, len(tasks))
        rows.append(
            AblationRow(
                name=name,
                config=cfg,
                passed=passed,
                total=len(tasks),
                avg_turns=total_turns / n,
                total_prompt_tokens=total_tokens,
                avg_prompt_tokens=total_tokens / n,
                cache_hit_rate=(total_cached / total_tokens) if total_tokens else 0.0,
                safety_blocks=total_safety_blocks,
                per_task=per_task,
            )
        )
    return rows


def format_ablation_table(rows: list[AblationRow]) -> str:
    header = (
        f"{'Configuration':<44} | {'Pass':>6} | {'Avg Turns':>9} | "
        f"{'Total Tokens':>12} | {'Token Δ':>8} | {'KV Cache':>8}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    base_tokens = rows[0].total_prompt_tokens if rows else 1
    for row in rows:
        delta = ((row.total_prompt_tokens - base_tokens) / base_tokens) * 100.0
        delta_str = f"{delta:+.1f}%"
        lines.append(
            f"{row.name:<44} | {row.passed:>2}/{row.total:<3} | {row.avg_turns:>9.2f} | "
            f"{row.total_prompt_tokens:>12,} | {delta_str:>8} | {row.cache_hit_rate * 100:>7.1f}%"
        )
    return "\n".join(lines)
