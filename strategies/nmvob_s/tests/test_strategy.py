from __future__ import annotations

import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType

from strategies.nmvob_s.strategy import NMVOBS
from strategies.nmvob_s.strategy import NMVOBSConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class NMVOBSTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy("nmvob_s", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, NMVOBS)
        self.assertIs(descriptor.config_cls, NMVOBSConfig)

    def test_source_defaults_are_explicitly_constructible(self) -> None:
        config = NMVOBSConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )

        self.assertEqual(config.starting_capital, 50000.0)
        self.assertEqual(config.leverage, 5.0)
        self.assertEqual(config.stop_loss_pillars, 0)
        self.assertEqual(config.take_profit_ratio, 1.0)
        self.assertEqual(config.macd_fast, 13)
        self.assertEqual(config.macd_slow, 21)
        self.assertEqual(config.macd_trigger, 9)
        self.assertEqual(config.macd_normalize, 50)
        self.assertEqual(config.macd_ma_type, 1)
        self.assertEqual(config.volatility_length, 100)
        self.assertEqual(config.bollinger_length, 34)
        self.assertEqual(config.bollinger_stddev, 2.0)

    def test_recommended_config_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(NMVOBSConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.volatility_length)
        self.assertFalse(payload["backtest"]["download"])

    def test_moving_average_types_preserve_source_selection(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0]

        self.assertEqual(NMVOBS._moving_average(values, 3, 2)[-1], 20.0 / 6.0)
        self.assertEqual(NMVOBS._moving_average(values, 3, 3)[-1], 3.0)
        self.assertAlmostEqual(NMVOBS._moving_average(values, 3, 1)[-1], 3.0)

    def test_cross_direction_matches_pine_semantics(self) -> None:
        self.assertTrue(NMVOBS._crossed([0.0, 1.0], [0.0, 0.5], upward=True))
        self.assertFalse(NMVOBS._crossed([0.0, 1.0], [0.0, 0.5], upward=False))
        self.assertTrue(NMVOBS._crossed([0.0, -1.0], [0.0, -0.5], upward=False))

    def test_historical_signal_state_can_remain_active(self) -> None:
        config = NMVOBSConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = NMVOBS(config)
        strategy._opens = [100.0] * 101
        strategy._highs = [101.0] * 101
        strategy._lows = [99.0] * 101
        strategy._closes = [100.0] * 101
        strategy._macd_signal_type = 1
        strategy._macd_signal_position = 4

        strategy._advance_signal_state()

        self.assertEqual(strategy._macd_signal_type, 1)
        self.assertEqual(strategy._macd_signal_position, 5)

    def test_entry_signal_preserves_long_direction(self) -> None:
        class SignalHarness(NMVOBS):
            @classmethod
            def _normalized_macd(cls, values, **kwargs):
                size = len(values)
                return [0.0] * (size - 2) + [0.0, 1.0], [0.0] * (size - 2) + [0.0, 0.5]

        closes = [90.0, 110.0] * 50 + [101.0]
        opens = closes[:-1] + [100.0]
        highs = [value + 0.1 for value in closes[:-1]] + [101.1]
        lows = [value - 0.1 for value in closes[:-1]] + [99.0]
        signal_type, position, side = SignalHarness._entry_signal(
            opens=opens,
            highs=highs,
            lows=lows,
            closes=closes,
            fast=13,
            slow=21,
            trigger=9,
            normalize=50,
            ma_type=1,
            volatility_length=100,
            bollinger_length=34,
            bollinger_stddev=2.0,
            signal_type=None,
            signal_position=20,
        )

        self.assertEqual((signal_type, position, side), (1, 0, OrderSide.BUY))

    def test_close_based_risk_lifecycle_is_symmetric(self) -> None:
        self.assertTrue(NMVOBS._exit_reached(is_long=True, close=95.0, stop_price=95.0, target_price=105.0))
        self.assertTrue(NMVOBS._exit_reached(is_long=True, close=105.0, stop_price=95.0, target_price=105.0))
        self.assertTrue(NMVOBS._exit_reached(is_long=False, close=105.0, stop_price=105.0, target_price=95.0))
        self.assertTrue(NMVOBS._exit_reached(is_long=False, close=95.0, stop_price=105.0, target_price=95.0))
        self.assertFalse(NMVOBS._exit_reached(is_long=True, close=100.0, stop_price=95.0, target_price=105.0))

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            self.assertTrue(source.read_text(encoding="utf-8").isascii(), source)


if __name__ == "__main__":
    unittest.main()
