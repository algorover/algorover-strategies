import importlib
import json
import math
import unittest
from pathlib import Path

from nautilus_trader.model.enums import OrderSide

from strategies.realtime_kline_tracking_grid.strategy import (
    RealtimeKlineTrackingGridConfig,
    TrackingGridState,
    build_grid,
    calculate_bounds,
)


PACKAGE_DIR = Path(__file__).parents[1]


class SignalTests(unittest.TestCase):
    def test_high_low_bounds_match_source_formula(self) -> None:
        lower, upper = calculate_bounds([100.0, 120.0, 90.0], "high_low", 3, 0.10)
        self.assertAlmostEqual(lower, 81.0)
        self.assertAlmostEqual(upper, 132.0)

    def test_average_bounds_match_source_formula(self) -> None:
        lower, upper = calculate_bounds([90.0, 100.0, 110.0], "average", 3, 0.10)
        self.assertAlmostEqual(lower, 90.0)
        self.assertAlmostEqual(upper, 110.0)

    def test_manual_grid_opens_and_closes_the_same_slot(self) -> None:
        state = TrackingGridState(
            auto_bounds=False,
            bound_source="high_low",
            bound_lookback=250,
            bound_deviation=0.10,
            upper_bound=100.0,
            lower_bound=80.0,
            grid_quantity=3,
            initial_balance=100.0,
        )
        self.assertEqual(build_grid(80.0, 100.0, 3), [80.0, 90.0, 100.0])

        entries = state.process_close(85.0)
        self.assertEqual([(item.side, item.slot) for item in entries], [(OrderSide.BUY, 1)])
        self.assertTrue(math.isclose(entries[0].quantity, 50.0 / 85.0))

        exits = state.process_close(101.0)
        self.assertEqual([(item.side, item.slot) for item in exits], [(OrderSide.SELL, 1)])
        self.assertEqual(exits[0].quantity, entries[0].quantity)

    def test_auto_grid_uses_prior_lines_before_refresh(self) -> None:
        state = TrackingGridState(
            auto_bounds=True,
            bound_source="high_low",
            bound_lookback=2,
            bound_deviation=0.0,
            upper_bound=1.0,
            lower_bound=1.0,
            grid_quantity=3,
            initial_balance=100.0,
            closes=[100.0, 120.0],
        )
        self.assertEqual(state.grid_lines, [100.0, 110.0, 120.0])
        actions = state.process_close(105.0)
        self.assertEqual([(item.side, item.slot) for item in actions], [(OrderSide.BUY, 1)])
        self.assertEqual(state.grid_lines, [105.0, 112.5, 120.0])

    def test_multiple_source_entry_ids_are_tracked_independently(self) -> None:
        state = TrackingGridState(
            auto_bounds=False,
            bound_source="high_low",
            bound_lookback=250,
            bound_deviation=0.10,
            upper_bound=100.0,
            lower_bound=70.0,
            grid_quantity=4,
            initial_balance=90.0,
        )
        entries = state.process_close(75.0)
        self.assertEqual([item.slot for item in entries], [1, 2])
        first_exit = state.process_close(95.0)
        self.assertEqual([item.slot for item in first_exit], [1])
        second_exit = state.process_close(101.0)
        self.assertEqual([item.slot for item in second_exit], [2])
        self.assertTrue(all(item.side == OrderSide.SELL for item in first_exit + second_exit))

    def test_preloaded_current_close_is_not_counted_twice(self) -> None:
        state = TrackingGridState(
            auto_bounds=True,
            bound_source="average",
            bound_lookback=3,
            bound_deviation=0.0,
            upper_bound=1.0,
            lower_bound=1.0,
            grid_quantity=3,
            initial_balance=100.0,
            closes=[80.0, 100.0, 120.0],
            current_close_included=True,
        )
        state.process_close(120.0)
        self.assertEqual(list(state.closes), [80.0, 100.0, 120.0])


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = RealtimeKlineTrackingGridConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL",
            auto_bounds=True,
            bound_source="high_low",
            bound_lookback=250,
            bound_deviation=0.10,
            upper_bound=0.285,
            lower_bound=0.225,
            grid_quantity=30,
            initial_balance=100.0,
            warmup_days=21,
        )
        self.assertTrue(config.auto_bounds)
        self.assertEqual(config.bound_source, "high_low")
        self.assertEqual(config.bound_lookback, 250)
        self.assertEqual(config.bound_deviation, 0.10)
        self.assertEqual(config.upper_bound, 0.285)
        self.assertEqual(config.lower_bound, 0.225)
        self.assertEqual(config.grid_quantity, 30)
        self.assertEqual(config.initial_balance, 100.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        document = json.loads((PACKAGE_DIR / "configs/default.json").read_text())
        values = document["strategy"]
        config = RealtimeKlineTrackingGridConfig(**values)
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(market["bar_type"].startswith(f"{market['instrument_id']}-"))
        hours_per_bar = 2
        required_days = math.ceil(int(config.bound_lookback) * hours_per_bar / 24)
        self.assertGreaterEqual(int(config.warmup_days), required_days)

    def test_package_exports_only_strategy_pair(self) -> None:
        package = importlib.import_module("strategies.realtime_kline_tracking_grid")
        self.assertEqual(
            package.__all__,
            ["RealtimeKlineTrackingGridConfig", "RealtimeKlineTrackingGrid"],
        )


if __name__ == "__main__":
    unittest.main()
