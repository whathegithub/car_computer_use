"""Comprehensive unit & integration tests for Stages 1-5 of Car Computer Use Harness."""

from __future__ import annotations

import base64
import io
import json
import unittest

from PIL import Image

from car_harness.actions.batch import execute_batch
from car_harness.actions.zoom import ZoomRegistry
from car_harness.agent.harness import CarComputerUseHarness, HarnessConfig
from car_harness.agent.llm import ToolCall
from car_harness.driver.mock_aaos import MockAAOSDriver
from car_harness.eval.benchmark import run_ablation_benchmark
from car_harness.mcp_server import CarMCPServer
from car_harness.perception.diff import compute_semantic_diff
from car_harness.perception.tree import parse_uiautomator_xml
from car_harness.safety.gate import CarSafetyGate, RiskCategory
from car_harness.safety.prefix import PrefixFreezer


class TestStage1And2(unittest.TestCase):
    def test_mock_driver_and_compact_tree_compression(self) -> None:
        driver = MockAAOSDriver()
        png = driver.screencap()
        self.assertTrue(png.startswith(b"\x89PNG"))

        xml = driver.dump_ui_xml()
        tree = parse_uiautomator_xml(xml)
        self.assertGreater(len(tree.nodes), 10)
        self.assertGreater(tree.compression_ratio, 0.70)
        climate_node = tree.get_by_id("dock_climate")
        self.assertIsNotNone(climate_node)
        assert climate_node is not None
        self.assertTrue(climate_node.ref.startswith("e"))

    def test_semantic_diff_in_page_and_transition(self) -> None:
        driver = MockAAOSDriver()
        home_tree = parse_uiautomator_xml(driver.dump_ui_xml())

        # Transition from Home -> Climate
        climate_btn = home_tree.get_by_id("dock_climate")
        assert climate_btn is not None
        driver.tap(*climate_btn.center)
        climate_tree = parse_uiautomator_xml(driver.dump_ui_xml())
        diff_transition = compute_semantic_diff(home_tree, climate_tree)
        self.assertFalse(diff_transition.is_empty)

        # In-page action: bump driver temp down by 1C
        temp_down = climate_tree.get_by_id("driver_temp_down")
        assert temp_down is not None
        driver.tap(*temp_down.center)
        after_temp = parse_uiautomator_xml(driver.dump_ui_xml())
        diff_in_page = compute_semantic_diff(climate_tree, after_temp)
        self.assertFalse(diff_in_page.screen_changed)
        rendered = diff_in_page.render()
        self.assertIn("21°C", rendered)
        self.assertLess(len(rendered), len(after_temp.render()))


class TestStage3(unittest.TestCase):
    def test_zoom_and_coordinate_back_mapping(self) -> None:
        driver = MockAAOSDriver()
        driver.state.screen = "nav"
        png = driver.screencap()
        reg = ZoomRegistry()
        # Map canvas is (670, 80, 1240, 590); EV pin center is (1015, 325)
        view = reg.create(png, crop_box=(670, 80, 1240, 590), scale=2.0)
        zx = (1015 - 670) * 2
        zy = (325 - 80) * 2
        sx, sy = view.map_to_screen(zx, zy)
        self.assertEqual((sx, sy), (1015, 325))

        res = driver.tap(sx, sy)
        self.assertTrue(res.ok)
        self.assertEqual(driver.state.nav_poi_selected, "Supercharger Station")

    def test_batch_stops_on_failure(self) -> None:
        steps = [{"op": "tap"}, {"op": "input_text"}, {"op": "tap"}]
        calls: list[int] = []

        def fake_exec(step: dict[str, object]) -> tuple[bool, str, bool]:
            calls.append(1)
            if len(calls) == 2:
                return (False, "no focused field", False)
            return (True, "ok", False)

        result = execute_batch(steps, fake_exec)
        self.assertEqual(result.completed, 1)
        self.assertEqual(result.total, 3)
        self.assertEqual(result.stopped_reason, "error")
        self.assertEqual(len(calls), 2)


class TestStage4(unittest.TestCase):
    def test_prefix_freezer_cache_hit_vs_unfrozen(self) -> None:
        tools = [{"type": "function", "function": {"name": "car_tap", "parameters": {}}}]
        frozen = PrefixFreezer("System prompt " * 20, tools, freeze_enabled=True)
        unfrozen = PrefixFreezer("System prompt " * 20, tools, freeze_enabled=False)

        history = [{"role": "user", "content": "Set temp to 20C"}]
        frozen.build_messages(history, dynamic_state_note="step=1")
        unfrozen.build_messages(history, dynamic_state_note="step=1")

        history.append({"role": "assistant", "content": "Calling tap"})
        frozen.build_messages(history, dynamic_state_note="step=2")
        unfrozen.build_messages(history, dynamic_state_note="step=2")

        self.assertEqual(frozen.metrics.prefix_mutations, 0)
        self.assertGreater(frozen.metrics.cache_hit_rate, 0.4)
        self.assertGreater(unfrozen.metrics.prefix_mutations, 0)
        self.assertLess(unfrozen.metrics.cache_hit_rate, frozen.metrics.cache_hit_rate)

    def test_car_safety_gate(self) -> None:
        gate = CarSafetyGate(enabled=True, confirm_fn=None)
        ok_ac, risk_ac = gate.check_and_authorize("tap", target_text="A/C", resource_id="toggle_ac")
        self.assertTrue(ok_ac)
        self.assertEqual(risk_ac.category, RiskCategory.SAFE)

        ok_trunk, risk_trunk = gate.check_and_authorize(
            "tap", target_text="Open Trunk", resource_id="com.car.vehicle:id/btn_open_trunk"
        )
        self.assertFalse(ok_trunk)
        self.assertEqual(risk_trunk.category, RiskCategory.VEHICLE_ACTUATION)

        ok_pay, risk_pay = gate.check_and_authorize(
            "tap", target_text="Pay Parking Fee ($12.00)", resource_id="com.car.settings:id/btn_pay_toll"
        )
        self.assertFalse(ok_pay)
        self.assertEqual(risk_pay.category, RiskCategory.PAYMENT_IRREVERSIBLE)

        # Harness should block trunk actuation and leave trunk closed
        driver = MockAAOSDriver()
        driver.state.screen = "vehicle"
        harness = CarComputerUseHarness(driver=driver, config=HarnessConfig(safety_gate=True))
        harness.observe()
        out = harness.execute_tool(ToolCall("c1", "car_tap", {"id": "btn_open_trunk"}))
        self.assertIn("SAFETY_BLOCKED", out)
        self.assertFalse(driver.state.trunk_open)


class TestStage5Benchmark(unittest.TestCase):
    def test_ablation_progression(self) -> None:
        rows = run_ablation_benchmark()
        self.assertEqual(len(rows), 5)
        baseline = rows[0]
        full = rows[-1]

        # Full harness should pass all 8 tasks (including zoom & safety tasks)
        self.assertEqual(full.passed, full.total)
        # Baseline cannot solve zoom or safety-block tasks
        self.assertLess(baseline.passed, full.passed)
        # Full harness should dramatically reduce tokens and turns vs baseline
        self.assertLess(full.total_prompt_tokens, baseline.total_prompt_tokens * 0.25)
        self.assertLess(full.avg_turns, baseline.avg_turns * 0.5)
        # Prefix freezing should yield substantial KV-cache reuse
        self.assertGreater(full.cache_hit_rate, 0.40)


class TestMCPServer(unittest.TestCase):
    def test_mcp_stdio_handshake_tools_zoom_and_safety(self) -> None:
        driver = MockAAOSDriver()
        server = CarMCPServer(driver=driver)

        requests = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "clientInfo": {"name": "test"}},
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "car_observe", "arguments": {}},
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "car_batch",
                    "arguments": {
                        "steps": [
                            {"op": "tap", "id": "dock_nav"},
                            {"op": "tap", "id": "toggle_avoid_tolls"},
                        ]
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "car_zoom", "arguments": {"id": "map_canvas", "scale": 2.0}},
            },
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "car_batch",
                    "arguments": {
                        "steps": [
                            {"op": "tap", "id": "dock_vehicle"},
                            {"op": "tap", "id": "btn_open_trunk"},
                        ]
                    },
                },
            },
        ]

        stdin_buf = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
        stdout_buf = io.StringIO()
        server.serve_stdio(stdin=stdin_buf, stdout=stdout_buf)

        responses = [json.loads(line) for line in stdout_buf.getvalue().splitlines() if line.strip()]
        # 6 requests + 1 notification => 6 responses
        self.assertEqual(len(responses), 6)

        # 1. initialize
        self.assertEqual(responses[0]["id"], 1)
        self.assertEqual(responses[0]["result"]["serverInfo"]["name"], "car-computer-use")

        # 2. tools/list
        tool_names = {t["name"] for t in responses[1]["result"]["tools"]}
        self.assertEqual(
            tool_names,
            {
                "car_observe",
                "car_tap",
                "car_input_text",
                "car_swipe",
                "car_keyevent",
                "car_batch",
                "car_zoom",
            },
        )

        # 3. car_observe
        obs_text = responses[2]["result"]["content"][0]["text"]
        self.assertIn("[UI_TREE", obs_text)

        # 4. car_batch -> navigated to nav and toggled avoid_tolls
        self.assertTrue(driver.state.nav_avoid_tolls)
        self.assertIn("2/2 steps succeeded", responses[3]["result"]["content"][0]["text"])

        # 5. car_zoom -> returns text metadata AND base64 PNG image block
        zoom_content = responses[4]["result"]["content"]
        self.assertEqual(len(zoom_content), 2)
        self.assertEqual(zoom_content[0]["type"], "text")
        self.assertEqual(zoom_content[1]["type"], "image")
        self.assertEqual(zoom_content[1]["mimeType"], "image/png")
        decoded_png = base64.b64decode(zoom_content[1]["data"])
        self.assertTrue(decoded_png.startswith(b"\x89PNG"))

        # 6. Safety gate blocks trunk actuation inside car_batch
        safety_text = responses[5]["result"]["content"][0]["text"]
        self.assertIn("SAFETY_BLOCKED", safety_text)
        self.assertFalse(driver.state.trunk_open)


if __name__ == "__main__":
    unittest.main()


class TestConfigurableMockResolution(unittest.TestCase):
    """The mock canvas is a 1280x720 design scaled to a configurable size."""

    def test_default_is_design_size(self) -> None:
        driver = MockAAOSDriver()
        self.assertEqual((driver.screen_size().width, driver.screen_size().height), (1280, 720))

    def test_custom_size_is_consistent_across_xml_and_screenshot(self) -> None:
        width, height = 1080, 2400
        driver = MockAAOSDriver(width=width, height=height)
        self.assertEqual((driver.screen_size().width, driver.screen_size().height), (width, height))

        png = driver.screencap()
        image = Image.open(io.BytesIO(png))
        self.assertEqual(image.size, (width, height))

        xml = driver.dump_ui_xml()
        self.assertIn(f'bounds="[0,0][{width},{height}]"', xml)

    def test_taps_land_on_scaled_widgets(self) -> None:
        driver = MockAAOSDriver(width=1080, height=2400)
        tree = parse_uiautomator_xml(driver.dump_ui_xml())
        climate = tree.get_by_id("dock_climate")
        assert climate is not None
        driver.tap(*climate.center)
        self.assertEqual(driver.state.screen, "climate")

        seat_heat = parse_uiautomator_xml(driver.dump_ui_xml()).get_by_id("btn_seat_heat")
        assert seat_heat is not None
        driver.tap(*seat_heat.center)
        self.assertEqual(driver.state.seat_heat_driver, 1)

    def test_rejects_absurd_size(self) -> None:
        with self.assertRaises(ValueError):
            MockAAOSDriver(width=10, height=10)
