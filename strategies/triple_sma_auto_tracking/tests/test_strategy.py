from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.triple_sma_auto_tracking.strategy import _SmoothedMovingAverage
from strategies.triple_sma_auto_tracking.strategy import TripleSmaAutoTracking
from strategies.triple_sma_auto_tracking.strategy import TripleSmaAutoTrackingConfig


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = TripleSmaAutoTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )

    def test_source_defaults(self) -> None:
        self.assertEqual(self.config.fast_period, 200)
        self.assertEqual(self.config.medium_period, 400)
        self.assertEqual(self.config.slow_period, 600)
        self.assertEqual(self.config.oscillator_period, 50)
        self.assertEqual(self.config.oscillator_smoothing, 5)
        self.assertEqual(self.config.upper_level, 95.0)
        self.assertEqual(self.config.lower_level, 5.0)
        self.assertEqual(self.config.max_intraday_filled_orders, 2500)
        self.assertEqual(
            (
                self.config.take_profit_1_pct,
                self.config.take_profit_2_pct,
                self.config.take_profit_3_pct,
            ),
            (1.0, 2.0, 6.0),
        )
        self.assertEqual(
            (
                self.config.take_profit_1_quantity_pct,
                self.config.take_profit_2_quantity_pct,
                self.config.take_profit_3_quantity_pct,
            ),
            (30.0, 30.0, 30.0),
        )

    def test_smma_uses_sma_seed_then_recursive_updates(self) -> None:
        average = _SmoothedMovingAverage(3)
        self.assertIsNone(average.update(1.0))
        self.assertIsNone(average.update(2.0))
        self.assertEqual(average.update(3.0), 2.0)
        self.assertEqual(average.update(5.0), 3.0)

    def test_signal_directions_match_source_crosses(self) -> None:
        self.assertEqual(
            TripleSmaAutoTracking._signal_direction(
                close=101.0,
                slow=100.0,
                previous_stoch=5.0,
                current_stoch=4.0,
                lower_level=5.0,
                upper_level=95.0,
            ),
            1,
        )
        self.assertEqual(
            TripleSmaAutoTracking._signal_direction(
                close=99.0,
                slow=100.0,
                previous_stoch=95.0,
                current_stoch=96.0,
                lower_level=5.0,
                upper_level=95.0,
            ),
            -1,
        )

    def test_signal_requires_slow_smma_trend_filter(self) -> None:
        direction = TripleSmaAutoTracking._signal_direction(
            close=99.0,
            slow=100.0,
            previous_stoch=6.0,
            current_stoch=4.0,
            lower_level=5.0,
            upper_level=95.0,
        )
        self.assertEqual(direction, 0)

    def test_stop_requires_close_beyond_all_three_smma_values(self) -> None:
        self.assertEqual(
            TripleSmaAutoTracking._stop_direction(
                close=90.0,
                fast=91.0,
                medium=92.0,
                slow=93.0,
            ),
            -1,
        )
        self.assertEqual(
            TripleSmaAutoTracking._stop_direction(
                close=92.0,
                fast=91.0,
                medium=93.0,
                slow=94.0,
            ),
            0,
        )

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = TripleSmaAutoTrackingConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            }
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(config.instrument_id, InstrumentId.from_str(market["instrument_id"]))
        self.assertEqual(config.bar_type, BarType.from_str(market["bar_type"]))
        self.assertIn(str(config.instrument_id), str(config.bar_type))
        self.assertLess(config.fast_period, config.medium_period)
        self.assertLess(config.medium_period, config.slow_period)
        self.assertLess(config.lower_level, config.upper_level)
        self.assertLessEqual(
            config.take_profit_1_quantity_pct
            + config.take_profit_2_quantity_pct
            + config.take_profit_3_quantity_pct,
            100.0,
        )

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("triple_sma_auto_tracking", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, TripleSmaAutoTracking)
        self.assertIs(descriptor.config_cls, TripleSmaAutoTrackingConfig)


if __name__ == "__main__":
    unittest.main()
