"""Comprehensive unit & integration tests for Stages 1-5 of Car Computer Use Harness."""

from __future__ import annotations

import unittest

from car_harness.actions.batch import execute_batch
from car_harness.actions.zoom import ZoomRegistry
from car_harness.agent.harness import CarComputerUseHarness, HarnessConfig
from car_harness.agent.llm import ToolCall
from car_harness.driver.mock_aaos import MockAAOSDriver
from car_harness.eval.benchmark import run_ablation_benchmark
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


if __name__ == "__main__":
    unittest.main()
