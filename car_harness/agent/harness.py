"""Core Android Automotive Computer Use Harness tying Stages 1-4 together."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from car_harness.actions.batch import execute_batch
from car_harness.actions.zoom import ZoomRegistry
from car_harness.driver.base import DeviceDriver
from car_harness.perception.diff import compute_semantic_diff
from car_harness.perception.tree import CompactNode, CompactTree, parse_uiautomator_xml
from car_harness.safety.gate import CarSafetyGate, RiskAssessment
from car_harness.safety.prefix import PrefixFreezer, estimate_tokens

from .llm import LLMClient, ToolCall


@dataclass
class HarnessConfig:
    compact_tree: bool = True
    semantic_diff: bool = True
    batch_enabled: bool = True
    zoom_enabled: bool = True
    prefix_freeze: bool = True
    safety_gate: bool = True
    max_turns: int = 20


@dataclass
class RunReport:
    instruction: str
    finished: bool
    final_message: str
    turns: int
    tool_calls: int
    prompt_tokens: int
    cached_prefix_tokens: int
    cache_hit_rate: float
    prefix_mutations: int
    safety_blocks: int
    trace: list[dict[str, Any]] = field(default_factory=list)


_BASE_SYSTEM_PROMPT = (
    "You are an Android Automotive (AAOS) in-vehicle Computer Use agent. "
    "Use the provided tools to inspect and control the head unit safely and accurately. "
    "Prefer short element refs (e.g. e1, e2) or resource ids when available. "
    "Use car_batch for predictable multi-step sequences, and car_zoom when inspecting "
    "custom map/canvas views that lack accessibility labels. "
    "If an action is blocked by the Car Safety Gate, stop and ask the driver for confirmation."
)


def build_tool_schemas(config: HarnessConfig) -> list[dict[str, Any]]:
    """Build deterministic OpenAI tool schemas based on enabled Harness stages."""
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "car_observe",
                "description": "Observe the current head-unit UI tree (compact or raw XML).",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "car_tap",
                "description": "Tap an element by short ref (e.g. 'e5'), resource id, zoom_id + (x, y), or screen (x, y).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ref": {"type": "string"},
                        "id": {"type": "string"},
                        "zoom_id": {"type": "string"},
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "car_input_text",
                "description": "Type text into the currently focused input field.",
                "parameters": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "car_swipe",
                "description": "Swipe from (x1, y1) to (x2, y2).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "x1": {"type": "integer"},
                        "y1": {"type": "integer"},
                        "x2": {"type": "integer"},
                        "y2": {"type": "integer"},
                        "duration_ms": {"type": "integer", "default": 300},
                    },
                    "required": ["x1", "y1", "x2", "y2"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "car_keyevent",
                "description": "Send an Android keyevent (HOME, BACK, ENTER, VOLUME_UP, VOLUME_DOWN).",
                "parameters": {
                    "type": "object",
                    "properties": {"key": {"type": "string"}},
                    "required": ["key"],
                },
            },
        },
    ]

    if config.batch_enabled:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "car_batch",
                    "description": "Execute a sequence of car actions in one turn, stopping immediately on error or safety block.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "steps": {
                                "type": "array",
                                "items": {"type": "object"},
                            }
                        },
                        "required": ["steps"],
                    },
                },
            }
        )

    if config.zoom_enabled:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "car_zoom",
                    "description": "Crop and upscale a screen region or element ref (e.g. map canvas) to inspect unlabeled visual details and map coordinates back to screen.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "ref": {"type": "string"},
                            "id": {"type": "string"},
                            "region": {
                                "type": "array",
                                "items": {"type": "integer"},
                                "minItems": 4,
                                "maxItems": 4,
                            },
                            "scale": {"type": "number", "default": 2.0},
                        },
                    },
                },
            }
        )
    return tools


class CarComputerUseHarness:
    """Orchestrates perception, actions, prefix freezing, safety gating, and LLM loop."""

    def __init__(
        self,
        driver: DeviceDriver,
        config: HarnessConfig | None = None,
        confirm_fn: Callable[[RiskAssessment], bool] | None = None,
    ) -> None:
        self.driver = driver
        self.config = config or HarnessConfig()
        self.safety_gate = CarSafetyGate(
            enabled=self.config.safety_gate,
            confirm_fn=confirm_fn,
        )
        self.zoom_registry = ZoomRegistry()
        self._last_tree: CompactTree | None = None
        self._last_raw_xml: str = ""

    # ------------------------------------------------------------------
    # Perception helpers
    # ------------------------------------------------------------------
    def observe(self) -> str:
        raw_xml = self.driver.dump_ui_xml()
        self._last_raw_xml = raw_xml
        tree = parse_uiautomator_xml(raw_xml)
        self._last_tree = tree
        sz = self.driver.screen_size()
        if self.config.compact_tree:
            return (
                f"[UI_TREE screen={sz.width}x{sz.height} "
                f"compact_chars={tree.compact_chars} raw_chars={tree.raw_xml_chars}]\n"
                f"{tree.render()}"
            )
        return f"[UI_XML screen={sz.width}x{sz.height} chars={len(raw_xml)}]\n{raw_xml}"

    def _refresh_tree(self) -> CompactTree:
        raw_xml = self.driver.dump_ui_xml()
        self._last_raw_xml = raw_xml
        tree = parse_uiautomator_xml(raw_xml)
        self._last_tree = tree
        return tree

    def _resolve_node(self, args: dict[str, Any]) -> CompactNode | None:
        if self._last_tree is None:
            self._refresh_tree()
        assert self._last_tree is not None
        if args.get("ref"):
            node = self._last_tree.get(str(args["ref"]))
            if node is not None:
                return node
        if args.get("id"):
            node = self._last_tree.get_by_id(str(args["id"]))
            if node is not None:
                return node
        return None

    # ------------------------------------------------------------------
    # Atomic action execution (with Safety Gate)
    # ------------------------------------------------------------------
    def _exec_single_step(self, op: str, args: dict[str, Any]) -> tuple[bool, str, bool]:
        """Execute one primitive action. Returns (ok, detail, blocked_by_safety)."""
        if op == "tap":
            node = self._resolve_node(args)
            target_text = node.label if node else ""
            target_rid = node.resource_id if node else str(args.get("id") or "")

            if node is not None:
                x, y = node.center
            elif args.get("zoom_id") and "x" in args and "y" in args:
                zview = self.zoom_registry.get(str(args["zoom_id"]))
                if zview is None:
                    return (False, f"unknown zoom_id {args['zoom_id']!r}", False)
                x, y = zview.map_to_screen(int(args["x"]), int(args["y"]))
                target_text = f"zoom({args['zoom_id']})->({x},{y})"
            elif "x" in args and "y" in args:
                x, y = int(args["x"]), int(args["y"])
                # Also check if coordinates land on a known node for safety inspection
                if self._last_tree is not None:
                    for n in self._last_tree.nodes:
                        x1, y1, x2, y2 = n.bounds
                        if n.clickable and x1 <= x <= x2 and y1 <= y <= y2:
                            target_text = n.label
                            target_rid = n.resource_id
                            break
            else:
                return (False, f"could not resolve tap target from {args}", False)

            allowed, risk = self.safety_gate.check_and_authorize(
                action_desc=f"tap ({x},{y})",
                target_text=target_text,
                resource_id=target_rid,
            )
            if not allowed:
                return (
                    False,
                    f"[SAFETY_BLOCKED:{risk.category.value}] {risk.reason} (target: {target_text or target_rid})",
                    True,
                )

            res = self.driver.tap(x, y)
            return (res.ok, res.detail, False)

        if op == "input_text":
            text = str(args.get("text") or "")
            res = self.driver.input_text(text)
            return (res.ok, res.detail, False)

        if op == "swipe":
            res = self.driver.swipe(
                int(args["x1"]),
                int(args["y1"]),
                int(args["x2"]),
                int(args["y2"]),
                int(args.get("duration_ms", 300)),
            )
            return (res.ok, res.detail, False)

        if op == "keyevent":
            res = self.driver.keyevent(args["key"])
            return (res.ok, res.detail, False)

        return (False, f"unsupported op {op!r}", False)

    # ------------------------------------------------------------------
    # Tool call dispatcher
    # ------------------------------------------------------------------
    def execute_tool(self, call: ToolCall) -> str:
        name = call.name
        args = call.arguments

        if name == "car_observe":
            return self.observe()

        if name == "car_zoom":
            if not self.config.zoom_enabled:
                return "[ERROR] car_zoom is disabled in this configuration."
            region = args.get("region")
            if not region:
                node = self._resolve_node(args)
                if node is None:
                    return f"[ERROR] car_zoom could not resolve target {args}"
                region = list(node.bounds)
            scale = float(args.get("scale", 2.0))
            png = self.driver.screencap()
            zview = self.zoom_registry.create(
                png_bytes=png,
                crop_box=(int(region[0]), int(region[1]), int(region[2]), int(region[3])),
                scale=scale,
            )
            return json.dumps(
                {
                    "zoom_id": zview.zoom_id,
                    "crop_box": list(zview.crop_box),
                    "scale": zview.scale,
                    "zoom_size": list(zview.zoom_size),
                    "png_bytes_len": len(zview.png_bytes),
                    "note": "Use car_tap(zoom_id=..., x=zx, y=zy) to tap inside this zoomed region.",
                }
            )

        if name == "car_batch":
            if not self.config.batch_enabled:
                return "[ERROR] car_batch is disabled in this configuration."
            steps = list(args.get("steps") or [])
            before = self._last_tree or self._refresh_tree()

            def _run_step(step: dict[str, Any]) -> tuple[bool, str, bool]:
                op = str(step.get("op") or step.get("action") or "tap")
                ok, detail, blocked = self._exec_single_step(op, step)
                if ok:
                    # Keep tree fresh between steps so id-based lookups work across transitions
                    self._refresh_tree()
                return (ok, detail, blocked)

            batch_res = execute_batch(steps, _run_step)
            after = self._refresh_tree()
            if self.config.semantic_diff:
                batch_res.diff_text = compute_semantic_diff(before, after).render()
            return batch_res.to_summary()

        # Primitive action tools: car_tap, car_input_text, car_swipe, car_keyevent
        op_map = {
            "car_tap": "tap",
            "car_input_text": "input_text",
            "car_swipe": "swipe",
            "car_keyevent": "keyevent",
        }
        if name in op_map:
            before = self._last_tree or self._refresh_tree()
            ok, detail, blocked = self._exec_single_step(op_map[name], args)
            if not ok:
                return f"[{'SAFETY_BLOCKED' if blocked else 'ERROR'}] {detail}"
            if self.config.semantic_diff:
                after = self._refresh_tree()
                diff_str = compute_semantic_diff(before, after).render()
                return f"[OK] {detail}\n{diff_str}"
            return f"[OK] {detail}"

        return f"[ERROR] Unknown tool {name!r}"

    # ------------------------------------------------------------------
    # Full Agent Loop
    # ------------------------------------------------------------------
    def run(self, instruction: str, llm: LLMClient) -> RunReport:
        tools = build_tool_schemas(self.config)
        freezer = PrefixFreezer(
            system_prompt=_BASE_SYSTEM_PROMPT,
            tools=tools,
            freeze_enabled=self.config.prefix_freeze,
        )

        # Initial observation is appended as user message (never mutating system prompt!)
        initial_obs = self.observe()
        history: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": f"Driver request: {instruction}\n\nInitial head-unit state:\n{initial_obs}",
            }
        ]

        total_tool_calls = 0
        trace: list[dict[str, Any]] = []
        final_message = ""
        finished = False

        for turn in range(1, self.config.max_turns + 1):
            dynamic_note = f"nodes={len(self._last_tree.nodes) if self._last_tree else 0}"
            messages = freezer.build_messages(history, dynamic_state_note=dynamic_note)
            resp = llm.chat(messages, freezer.tools)

            if not resp.tool_calls:
                final_message = resp.content
                finished = True
                history.append({"role": "assistant", "content": resp.content})
                trace.append({"turn": turn, "assistant": resp.content})
                break

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": resp.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, sort_keys=True),
                        },
                    }
                    for tc in resp.tool_calls
                ],
            }
            history.append(assistant_msg)

            turn_tools: list[dict[str, Any]] = []
            for tc in resp.tool_calls:
                total_tool_calls += 1
                result_text = self.execute_tool(tc)
                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": result_text,
                    }
                )
                turn_tools.append(
                    {
                        "tool": tc.name,
                        "args": tc.arguments,
                        "result_chars": len(result_text),
                        "result_tokens_est": estimate_tokens(result_text),
                    }
                )
            trace.append({"turn": turn, "tools": turn_tools})

        return RunReport(
            instruction=instruction,
            finished=finished,
            final_message=final_message,
            turns=freezer.metrics.turns,
            tool_calls=total_tool_calls,
            prompt_tokens=freezer.metrics.total_prompt_tokens,
            cached_prefix_tokens=freezer.metrics.cached_prefix_tokens,
            cache_hit_rate=freezer.metrics.cache_hit_rate,
            prefix_mutations=freezer.metrics.prefix_mutations,
            safety_blocks=len(self.safety_gate.blocked_events),
            trace=trace,
        )
