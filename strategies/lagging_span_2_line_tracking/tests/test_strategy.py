from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.lagging_span_2_line_tracking.strategy import _DelayedDonchianMidpoint
from strategies.lagging_span_2_line_tracking.strategy import (
    LaggingSpan2LineTrackingStrategyConfig,
)
from strategies.lagging_span_2_line_tracking.strategy import crossover_signal
from strategies.lagging_span_2_line_tracking.strategy import protective_prices


class CrossoverSignalTests(unittest.TestCase):
    def test_upward_crossover_returns_long(self) -> None:
        self.assertEqual(
            crossover_signal(
                previous_close=99.0,
                close=101.0,
                previous_line=100.0,
                line=100.0,
                long_only=False,
            ),
            "LONG",
        )

    def test_downward_crossover_returns_short(self) -> None:
        self.assertEqual(
            crossover_signal(
                previous_close=101.0,
                close=99.0,
                previous_line=100.0,
                line=100.0,
                long_only=False,
            ),
            "SHORT",
        )

    def test_long_only_suppresses_only_short_entries(self) -> None:
        self.assertIsNone(
            crossover_signal(
                previous_close=101.0,
                close=99.0,
                previous_line=100.0,
                line=100.0,
                long_only=True,
            )
        )
        self.assertEqual(
            crossover_signal(
                previous_close=99.0,
                close=101.0,
                previous_line=100.0,
                line=100.0,
                long_only=True,
            ),
            "LONG",
        )

    def test_no_crossover_returns_none(self) -> None:
        self.assertIsNone(
            crossover_signal(
                previous_close=101.0,
                close=102.0,
                previous_line=100.0,
                line=100.5,
                long_only=False,
            )
        )


class DelayedDonchianTests(unittest.TestCase):
    def test_waits_for_period_and_displacement(self) -> None:
        line = _DelayedDonchianMidpoint(period=3, displacement=2)
        self.assertIsNone(line.update(11.0, 9.0))
        self.assertIsNone(line.update(13.0, 8.0))
        self.assertIsNone(line.update(12.0, 10.0))
        self.assertEqual(line.update(14.0, 11.0), 10.5)


class ProtectivePriceTests(unittest.TestCase):
    def test_long_prices_use_direction_specific_tick_distances(self) -> None:
        self.assertEqual(
            protective_prices(
                entry_price=30000.0,
                tick_size=0.1,
                side=OrderSide.BUY,
                take_profit_ticks=10000,
                stop_loss_ticks=7500,
            ),
            (31000.0, 29250.0),
        )

    def test_short_prices_use_direction_specific_tick_distances(self) -> None:
        self.assertEqual(
            protective_prices(
                entry_price=30000.0,
                tick_size=0.1,
                side=OrderSide.SELL,
                take_profit_ticks=20000,
                stop_loss_ticks=7500,
            ),
            (28000.0, 30750.0),
        )


class ConfigurationTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_source_defaults(self) -> None:
        config = LaggingSpan2LineTrackingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            lagging_span_period=52,
            displacement=26,
            long_only=False,
            long_take_profit_ticks=10000,
            long_stop_loss_ticks=7500,
            short_take_profit_ticks=20000,
            short_stop_loss_ticks=7500,
        )
        self.assertEqual(config.lagging_span_period, 52)
        self.assertEqual(config.displacement, 26)
        self.assertFalse(config.long_only)
        self.assertEqual(config.long_take_profit_ticks, 10000)
        self.assertEqual(config.long_stop_loss_ticks, 7500)
        self.assertEqual(config.short_take_profit_ticks, 20000)
        self.assertEqual(config.short_stop_loss_ticks, 7500)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        config = LaggingSpan2LineTrackingStrategyConfig(**preset["strategy"])
        market = preset["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        required_hours = config.lagging_span_period + config.displacement
        self.assertGreaterEqual(config.warmup_days * 24, required_hours)


if __name__ == "__main__":
    unittest.main()
