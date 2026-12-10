"""CLI for Android Automotive (AAOS) Computer Use Harness."""

from __future__ import annotations

import argparse
import sys

from car_harness.agent.harness import CarComputerUseHarness, HarnessConfig
from car_harness.agent.llm import OpenAICompatibleClient
from car_harness.driver.adb import ADBDriver, find_adb_binary
from car_harness.driver.mock_aaos import MockAAOSDriver
from car_harness.eval.benchmark import format_ablation_table, run_ablation_benchmark
from car_harness.mcp_server import CarMCPServer
from car_harness.perception.tree import parse_uiautomator_xml
from car_harness.safety.gate import RiskAssessment


def _prompt_confirm(risk: RiskAssessment) -> bool:
    print(f"\n[SAFETY GATE - {risk.category.value}] {risk.reason}")
    print(f"  Target: {risk.target_summary}")
    try:
        ans = input("  Confirm execution? [y/N]: ").strip().lower()
    except EOFError:
        return False
    return ans in ("y", "yes")


def _make_driver(
    backend: str,
    serial: str | None,
    width: int | None = None,
    height: int | None = None,
) -> ADBDriver | MockAAOSDriver:
    if backend == "adb":
        return ADBDriver(serial=serial)
    return MockAAOSDriver(width=width, height=height)


def cmd_doctor(_args: argparse.Namespace) -> int:
    adb_bin = find_adb_binary()
    print(f"ADB binary : {adb_bin or 'NOT FOUND'}")
    if adb_bin:
        devices = ADBDriver.list_devices(adb_bin)
        if devices:
            print("ADB devices:")
            for d in devices:
                print(f"  - {d['serial']} ({d['state']}) {d['info']}")
        else:
            print("ADB devices: none connected (start AAOS emulator or plug in USB)")
    else:
        print("Tip: Install Android Platform Tools via `brew install --cask android-platform-tools`")
        print("     or install Android Studio + Automotive (AAOS) AVD system image.")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    driver = _make_driver(args.backend, args.serial, args.width, args.height)
    xml = driver.dump_ui_xml()
    tree = parse_uiautomator_xml(xml)
    print(
        f"Screen: {driver.screen_size().width}x{driver.screen_size().height} | "
        f"Raw XML: {tree.raw_xml_chars:,} chars -> Compact: {tree.compact_chars:,} chars "
        f"({tree.compression_ratio * 100:.1f}% reduction)\n"
    )
    print(tree.render())
    return 0


def cmd_eval(_args: argparse.Namespace) -> int:
    rows = run_ablation_benchmark()
    print("\n=== Stage 5: AAOS Computer Use Harness Ablation Benchmark (8 Tasks) ===\n")
    print(format_ablation_table(rows))
    print()
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    driver = _make_driver(args.backend, args.serial, args.width, args.height)
    config = HarnessConfig(
        compact_tree=not args.no_compact,
        semantic_diff=not args.no_diff,
        batch_enabled=not args.no_batch,
        zoom_enabled=not args.no_zoom,
        prefix_freeze=not args.no_prefix_freeze,
        safety_gate=not args.no_safety_gate,
        max_turns=args.max_turns,
    )
    confirm_fn = _prompt_confirm if args.interactive_confirm else None
    harness = CarComputerUseHarness(driver=driver, config=config, confirm_fn=confirm_fn)
    llm = OpenAICompatibleClient(
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.model,
    )
    report = harness.run(args.instruction, llm)
    print(f"\nFinished: {report.finished} | Turns: {report.turns} | Tool calls: {report.tool_calls}")
    print(
        f"Prompt tokens (est): {report.prompt_tokens:,} | "
        f"KV Cache hit: {report.cache_hit_rate * 100:.1f}% | "
        f"Safety blocks: {report.safety_blocks}"
    )
    print(f"Final response: {report.final_message}")
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    driver = (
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="car-harness",
        description="Android Automotive (AAOS) Computer Use Harness CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check ADB binary and connected AAOS devices")
    p_doc.set_defaults(func=cmd_doctor)

    p_ins = sub.add_parser("inspect", help="Dump and compress current UI tree")
    p_ins.add_argument("--backend", choices=["mock", "adb"], default="mock")
    p_ins.add_argument("--serial", default=None)
    p_ins.add_argument("--width", type=int, default=None, help="Mock canvas width (default 1280)")
    p_ins.add_argument("--height", type=int, default=None, help="Mock canvas height (default 720)")
    p_ins.set_defaults(func=cmd_inspect)

    p_eval = sub.add_parser("eval", help="Run Stage 5 ablation benchmark across 8 AAOS tasks")
    p_eval.set_defaults(func=cmd_eval)

    p_run = sub.add_parser("run", help="Run an instruction with an OpenAI-compatible LLM")
    p_run.add_argument("instruction", help="Natural language driver instruction")
    p_run.add_argument("--backend", choices=["mock", "adb"], default="mock")
    p_run.add_argument("--serial", default=None)
    p_run.add_argument("--width", type=int, default=None, help="Mock canvas width (default 1280)")
    p_run.add_argument("--height", type=int, default=None, help="Mock canvas height (default 720)")
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--base-url", default=None)
    p_run.add_argument("--api-key", default=None)
    p_run.add_argument("--max-turns", type=int, default=15)
    p_run.add_argument("--interactive-confirm", action="store_true")
    p_run.add_argument("--no-compact", action="store_true")
    p_run.add_argument("--no-diff", action="store_true")
    p_run.add_argument("--no-batch", action="store_true")
    p_run.add_argument("--no-zoom", action="store_true")
    p_run.add_argument("--no-prefix-freeze", action="store_true")
    p_run.add_argument("--no-safety-gate", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_mcp = sub.add_parser("mcp", help="Run as a standard MCP stdio server for external Agent Harnesses")
    p_mcp.add_argument("--backend", choices=["mock", "adb"], default="mock")
    p_mcp.add_argument("--serial", default=None)
    p_mcp.add_argument("--display-id", type=int, default=None)
    p_mcp.add_argument("--width", type=int, default=None, help="Mock canvas width (default 1280)")
    p_mcp.add_argument("--height", type=int, default=None, help="Mock canvas height (default 720)")
    p_mcp.add_argument("--no-compact", action="store_true")
    p_mcp.add_argument("--no-diff", action="store_true")
    p_mcp.add_argument("--no-batch", action="store_true")
    p_mcp.add_argument("--no-zoom", action="store_true")
    p_mcp.add_argument("--no-safety-gate", action="store_true")
    p_mcp.set_defaults(func=cmd_mcp)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
