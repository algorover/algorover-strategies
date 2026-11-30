"""Focused tests for the MACD Bollinger momentum trend strategy."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.macd_bollinger_momentum_trend.strategy import _MacdBands
from strategies.macd_bollinger_momentum_trend.strategy import _MovingAverage
from strategies.macd_bollinger_momentum_trend.strategy import MacdBollingerMomentumTrend
from strategies.macd_bollinger_momentum_trend.strategy import MacdBollingerMomentumTrendConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class MacdBollingerMomentumTrendTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy(
            "macd_bollinger_momentum_trend",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, MacdBollingerMomentumTrend)
        self.assertIs(descriptor.config_cls, MacdBollingerMomentumTrendConfig)

    def test_source_defaults_are_explicitly_constructible(self) -> None:
        config = MacdBollingerMomentumTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=8,
            slow_length=21,
            ma_type=1,
            bb_length=40,
            bb_multiplier=2.0,
            warmup_days=61,
        )

        self.assertEqual(config.fast_length, 8)
        self.assertEqual(config.slow_length, 21)
        self.assertEqual(config.ma_type, 1)
        self.assertEqual(config.bb_length, 40)
        self.assertEqual(config.bb_multiplier, 2.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(MacdBollingerMomentumTrendConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.slow_length + config.bb_length)

    def test_signal_direction_matches_source_crossovers(self) -> None:
        long_side = _MacdBands.signal_side(
            previous_macd=-3.0,
            previous_upper=2.0,
            previous_lower=-2.0,
            current_macd=-1.0,
            current_upper=2.0,
            current_lower=-2.0,
        )
        short_side = _MacdBands.signal_side(
            previous_macd=3.0,
            previous_upper=2.0,
            previous_lower=-2.0,
            current_macd=1.0,
            current_upper=2.0,
            current_lower=-2.0,
        )

        self.assertEqual(long_side, OrderSide.BUY)
        self.assertEqual(short_side, OrderSide.SELL)

    def test_moving_average_modes_match_known_values(self) -> None:
        expected = {1: 3.0, 2: 3.0, 3: 22.0 / 6.0, 4: 5.0}
        for ma_type, final_value in expected.items():
            average = _MovingAverage(3, ma_type)
            values = [average.update(value) for value in (1.0, 3.0, 5.0)]
            self.assertIsNone(values[0])
            self.assertIsNone(values[1])
            self.assertAlmostEqual(values[2], final_value)

    def test_marketplace_keeps_assigned_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))

        self.assertTrue(marketplace["version"])

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


if __name__ == "__main__":
    unittest.main()
