from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.multi_timeframe_rsi_moving_average.strategy import MultiTimeframeRsiMovingAverage
from strategies.multi_timeframe_rsi_moving_average.strategy import MultiTimeframeRsiMovingAverageConfig


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = MultiTimeframeRsiMovingAverageConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.strategy = MultiTimeframeRsiMovingAverage(self.config)

    def test_source_defaults_from_explicit_config(self) -> None:
        self.assertTrue(self.config.use_swing_exits)
        self.assertEqual(self.config.swing_lookback, 20)
        self.assertEqual(self.config.stop_loss_expander, 10.0)
        self.assertEqual(self.config.take_profit_expander, 30.0)
        self.assertFalse(self.config.reverse_trades)
        self.assertFalse(self.config.use_trailing_stop)
        self.assertEqual(self.config.rsi_source, "close")
        self.assertEqual(self.config.oversold_level, 20.0)
        self.assertEqual(self.config.overbought_level, 80.0)
        self.assertEqual(self.config.smooth_k, 3)
        self.assertEqual(self.config.smooth_d, 3)
        self.assertEqual(self.config.rsi_period, 14)
        self.assertEqual(self.config.stoch_period, 14)
        self.assertEqual(self.config.wma_period, 144)

    def test_long_signal_preserves_source_direction(self) -> None:
        direction = self.strategy._signal_direction(
            previous_k=10.0,
            previous_d=12.0,
            current_k=16.0,
            current_d=14.0,
            sma=101.0,
            wma=100.0,
            oversold=20.0,
            overbought=80.0,
        )
        self.assertEqual(direction, 1)

    def test_short_signal_preserves_source_direction(self) -> None:
        direction = self.strategy._signal_direction(
            previous_k=90.0,
            previous_d=88.0,
            current_k=84.0,
            current_d=86.0,
            sma=99.0,
            wma=100.0,
            oversold=20.0,
            overbought=80.0,
        )
        self.assertEqual(direction, -1)

    def test_signal_requires_both_cross_and_trend_filter(self) -> None:
        direction = self.strategy._signal_direction(
            previous_k=10.0,
            previous_d=12.0,
            current_k=16.0,
            current_d=14.0,
            sma=99.0,
            wma=100.0,
            oversold=20.0,
            overbought=80.0,
        )
        self.assertEqual(direction, 0)

    def test_source_price_variants(self) -> None:
        bar = (10.0, 14.0, 8.0, 12.0)
        self.assertEqual(self.strategy._source_value(bar, "close"), 12.0)
        self.assertEqual(self.strategy._source_value(bar, "hl2"), 11.0)
        self.assertEqual(self.strategy._source_value(bar, "hlc3"), 34.0 / 3.0)
        self.assertEqual(self.strategy._source_value(bar, "hlcc4"), 11.5)
        self.assertEqual(self.strategy._source_value(bar, "ohlc4"), 11.0)

    def test_long_exit_levels_preserve_source_formula(self) -> None:
        self.strategy._atr = 5.0
        for index in range(20):
            self.strategy._bars.append((100.0, 110.0 + index, 90.0 + index, 105.0))
        self.strategy._set_exit_levels(1, 120.0)
        self.assertEqual(self.strategy._stop_price, 80.0)
        self.assertEqual(self.strategy._take_profit_price, 180.0)

    def test_short_exit_levels_preserve_source_formula(self) -> None:
        self.strategy._atr = 5.0
        for index in range(20):
            self.strategy._bars.append((100.0, 110.0 + index, 90.0 + index, 105.0))
        self.strategy._set_exit_levels(-1, 120.0)
        self.assertEqual(self.strategy._stop_price, 139.0)
        self.assertEqual(self.strategy._take_profit_price, 81.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        values = dict(document["strategy"])
        instrument_id = InstrumentId.from_str(values.pop("instrument_id"))
        bar_type = BarType.from_str(values.pop("bar_type"))
        config = MultiTimeframeRsiMovingAverageConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **values,
        )
        MultiTimeframeRsiMovingAverage(config)
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.wma_period)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "multi_timeframe_rsi_moving_average",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, MultiTimeframeRsiMovingAverage)
        self.assertIs(descriptor.config_cls, MultiTimeframeRsiMovingAverageConfig)


if __name__ == "__main__":
    unittest.main()
