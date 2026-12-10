"""Standard MCP (Model Context Protocol) stdio server for Car Computer Use Harness.

Zero external dependencies (pure Python stdlib JSON-RPC 2.0 over newline-delimited stdio).
Exposes the Stage 1-4 car tools (`car_observe`, `car_tap`, `car_input_text`,
`car_swipe`, `car_keyevent`, `car_batch`, `car_zoom`) to any MCP-compatible
outer Agent Harness (DeepSeek Harness, Antigravity, Claude Code, Cursor, LangGraph, etc.).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, TextIO

from car_harness import __version__
from car_harness.agent.harness import CarComputerUseHarness, HarnessConfig, build_tool_schemas
from car_harness.agent.llm import ToolCall
from car_harness.driver.adb import ADBDriver
from car_harness.driver.base import DeviceDriver
from car_harness.driver.mock_aaos import MockAAOSDriver

DEFAULT_PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_PROTOCOL_VERSIONS = {"2024-11-05", "2025-03-26", "2025-06-18"}


def _openai_tools_to_mcp(config: HarnessConfig) -> list[dict[str, Any]]:
    """Convert canonical OpenAI tool schemas into standard MCP tool definitions."""
    mcp_tools: list[dict[str, Any]] = []
    for entry in build_tool_schemas(config):
        fn = entry["function"]
        mcp_tools.append(
            {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "inputSchema": fn.get("parameters", {"type": "object", "properties": {}}),
            }
        )
    return mcp_tools


class CarMCPServer:
    """Stateless JSON-RPC 2.0 MCP server wrapping a live CarComputerUseHarness session."""

    def __init__(
        self,
        driver: DeviceDriver,
        config: HarnessConfig | None = None,
        server_name: str = "car-computer-use",
    ) -> None:
        self.config = config or HarnessConfig()
        self.harness = CarComputerUseHarness(driver=driver, config=self.config)
        self.server_name = server_name
        self._mcp_tools = _openai_tools_to_mcp(self.config)

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Handle a single JSON-RPC 2.0 request/notification. Returns None for notifications."""
        msg_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}

        # Notifications have no `id` and must not produce a JSON-RPC response.
        if msg_id is None and isinstance(method, str) and method.startswith("notifications/"):
            return None

        if method == "initialize":
            client_version = str(params.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION)
            negotiated = (
                client_version
                if client_version in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            return self._ok(
                msg_id,
                {
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": {"listChanged": False},
                    },
                    "serverInfo": {
                        "name": self.server_name,
                        "version": __version__,
                    },
                },
            )

        if method == "ping":
            return self._ok(msg_id, {})

        if method == "tools/list":
            return self._ok(msg_id, {"tools": self._mcp_tools})

        if method == "tools/call":
            return self._handle_tool_call(msg_id, params)

        if msg_id is None:
            return None
        return self._error(msg_id, -32601, f"Method not found: {method!r}")

    def _handle_tool_call(self, msg_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        name = str(params.get("name") or "")
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            return self._error(msg_id, -32602, "Tool `arguments` must be a JSON object.")

        valid_names = {t["name"] for t in self._mcp_tools}
        if name not in valid_names:
            return self._error(msg_id, -32602, f"Unknown tool: {name!r}")

        call = ToolCall(id=f"mcp_{msg_id}", name=name, arguments=arguments)
        try:
            result_text = self.harness.execute_tool(call)
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            return self._ok(
                msg_id,
                {
                    "content": [{"type": "text", "text": f"[ERROR] {exc}"}],
                    "isError": True,
                },
            )

        content: list[dict[str, Any]] = [{"type": "text", "text": result_text}]

        # For `car_zoom`, attach the upscaled PNG as a standard MCP image block so
        # multimodal outer Harnesses can directly inspect unlabeled map/canvas views.
        if name == "car_zoom" and not result_text.startswith("[ERROR]"):
            try:
                meta = json.loads(result_text)
                zview = self.harness.zoom_registry.get(str(meta.get("zoom_id") or ""))
                if zview is not None:
                    content.append(
                        {
                            "type": "image",
                            "data": zview.to_base64(),
                            "mimeType": "image/png",
                        }
                    )
            except (json.JSONDecodeError, KeyError):
                pass

        is_error = result_text.startswith("[ERROR]")
        return self._ok(
            msg_id,
            {
                "content": content,
                "isError": is_error,
            },
        )

    @staticmethod
    def _ok(msg_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    @staticmethod
    def _error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": code, "message": message},
        }

    def serve_stdio(
        self,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        """Run the newline-delimited JSON-RPC 2.0 MCP loop on stdio."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout

        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                resp = self._error(None, -32700, f"Parse error: {exc}")
                out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out_stream.flush()
                continue

            if not isinstance(msg, dict):
                resp = self._error(None, -32600, "Invalid Request: expected JSON object.")
                out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out_stream.flush()
                continue

            resp = self.handle_message(msg)
            if resp is not None:
                out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out_stream.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="car-harness-mcp",
        description="Run Android Automotive (AAOS) Computer Use Harness as an MCP stdio server.",
    )
    parser.add_argument("--backend", choices=["mock", "adb"], default="mock")
    parser.add_argument("--serial", default=None, help="ADB device serial (when --backend adb)")
    parser.add_argument("--display-id", type=int, default=None, help="Android display ID (for multi-display AAOS)")
    parser.add_argument("--width", type=int, default=None, help="Mock canvas width (default 1280)")
    parser.add_argument("--height", type=int, default=None, help="Mock canvas height (default 720)")
    parser.add_argument("--no-compact", action="store_true")
    parser.add_argument("--no-diff", action="store_true")
    parser.add_argument("--no-batch", action="store_true")
    parser.add_argument("--no-zoom", action="store_true")
    parser.add_argument("--no-safety-gate", action="store_true")
    args = parser.parse_args(argv)

    driver: DeviceDriver = (
        ADBDriver(serial=args.serial, display_id=args.display_id)
        if args.backend == "adb"
        else MockAAOSDriver(width=args.width, height=args.height)
    )
    config = HarnessConfig(
        compact_tree=not args.no_compact,
        semantic_diff=not args.no_diff,
        batch_enabled=not args.no_batch,
        zoom_enabled=not args.no_zoom,
        safety_gate=not args.no_safety_gate,
    )
    server = CarMCPServer(driver=driver, config=config)
    print(
        f"[car-computer-use] MCP stdio server ready (backend={args.backend})",
        file=sys.stderr,
        flush=True,
    )
    server.serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
