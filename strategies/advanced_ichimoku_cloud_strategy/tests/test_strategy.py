from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.advanced_ichimoku_cloud_strategy.strategy import _DonchianMidpoint
from strategies.advanced_ichimoku_cloud_strategy.strategy import AdvancedIchimokuCloudStrategyConfig
from strategies.advanced_ichimoku_cloud_strategy.strategy import cloud_direction
from strategies.advanced_ichimoku_cloud_strategy.strategy import ichimoku_signal


class CloudDirectionTests(unittest.TestCase):
    def test_higher_first_line_returns_long(self) -> None:
        self.assertEqual(cloud_direction(101.0, 100.0), "LONG")

    def test_lower_first_line_returns_short(self) -> None:
        self.assertEqual(cloud_direction(99.0, 100.0), "SHORT")

    def test_equal_lines_preserve_current_position(self) -> None:
        self.assertIsNone(cloud_direction(100.0, 100.0))

    def test_source_averages_determine_direction(self) -> None:
        self.assertEqual(
            ichimoku_signal(
                conversion=12.0,
                base=9.0,
                leading_span_b=7.0,
                pivot_1=9.0,
                pivot_2=7.0,
            ),
            "LONG",
        )


class DonchianMidpointTests(unittest.TestCase):
    def test_waits_for_full_window_and_uses_highest_high_and_lowest_low(self) -> None:
        window = _DonchianMidpoint(period=3)
        self.assertIsNone(window.update(11.0, 8.0))
        self.assertIsNone(window.update(13.0, 9.0))
        self.assertEqual(window.update(12.0, 7.0), 10.0)
        self.assertEqual(window.update(15.0, 10.0), 11.0)


class ConfigurationTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_source_defaults(self) -> None:
        config = AdvancedIchimokuCloudStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
            ),
            conversion_period=9,
            base_period=26,
            leading_span_b_period=52,
            pivot_period_1=17,
            pivot_period_2=39,
            displacement=26,
            multiplier_1=1.618,
            multiplier_2=0.618,
        )
        self.assertEqual(config.conversion_period, 9)
        self.assertEqual(config.base_period, 26)
        self.assertEqual(config.leading_span_b_period, 52)
        self.assertEqual(config.pivot_period_1, 17)
        self.assertEqual(config.pivot_period_2, 39)
        self.assertEqual(config.displacement, 26)
        self.assertEqual(config.multiplier_1, 1.618)
        self.assertEqual(config.multiplier_2, 0.618)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = AdvancedIchimokuCloudStrategyConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreaterEqual(config.warmup_days, config.leading_span_b_period)


if __name__ == "__main__":
    unittest.main()
