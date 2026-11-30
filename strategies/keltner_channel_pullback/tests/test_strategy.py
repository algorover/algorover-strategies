from __future__ import annotations

import unittest
from collections import deque

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.keltner_channel_pullback import KeltnerChannelPullback
from strategies.keltner_channel_pullback import KeltnerChannelPullbackConfig


class StrategyTests(unittest.TestCase):
    def make_strategy(self, **overrides) -> KeltnerChannelPullback:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        }
        values.update(overrides)
        return KeltnerChannelPullback(KeltnerChannelPullbackConfig(**values))

    def test_fmz_defaults_construct(self):
        strategy = self.make_strategy()
        self.assertEqual(strategy.config.keltner_length, 200)
        self.assertEqual(strategy.config.atr_length, 200)
        self.assertEqual(strategy.config.keltner_deviation, 8.0)
        self.assertFalse(strategy.config.close_on_sma_touch)
        self.assertFalse(strategy.config.enter_on_border_touch_from_inside)
        self.assertEqual(strategy.config.stop_loss_ticks, 50)
        self.assertEqual(strategy.config.order_fraction, 0.00611)

    def test_sma_and_wilder_atr_warm_up_before_signals(self):
        strategy = self.make_strategy(
            keltner_length=2,
            atr_length=2,
            keltner_deviation=1.0,
        )
        self.assertIsNone(strategy._advance(11.0, 9.0, 10.0))
        self.assertIsNone(strategy._advance(13.0, 9.0, 12.0))
        self.assertAlmostEqual(strategy._previous_sma, 11.0)
        self.assertAlmostEqual(strategy._atr, 3.0)
        strategy._advance(15.0, 11.0, 14.0)
        self.assertAlmostEqual(strategy._previous_sma, 13.0)
        self.assertAlmostEqual(strategy._atr, 3.5)

    def test_default_crosses_preserve_long_and_short_direction(self):
        long_strategy = self.make_strategy(
            keltner_length=2,
            atr_length=2,
            keltner_deviation=1.0,
        )
        long_strategy._closes = deque([100.0, 90.0], maxlen=2)
        long_strategy._atr = 1.0
        long_strategy._previous_close = 90.0
        long_strategy._previous_sma = 95.0
        long_strategy._previous_top = 96.0
        long_strategy._previous_bottom = 94.0
        long_signal = long_strategy._advance(100.0, 99.0, 100.0)
        self.assertEqual(long_signal[:2], (True, False))

        short_strategy = self.make_strategy(
            keltner_length=2,
            atr_length=2,
            keltner_deviation=1.0,
        )
        short_strategy._closes = deque([100.0, 110.0], maxlen=2)
        short_strategy._atr = 1.0
        short_strategy._previous_close = 110.0
        short_strategy._previous_sma = 105.0
        short_strategy._previous_top = 106.0
        short_strategy._previous_bottom = 104.0
        short_signal = short_strategy._advance(101.0, 100.0, 100.0)
        self.assertEqual(short_signal[:2], (False, True))

    def test_inside_touch_preserves_source_long_sell_branch(self):
        strategy = self.make_strategy(
            keltner_length=2,
            atr_length=2,
            keltner_deviation=1.0,
            enter_on_border_touch_from_inside=True,
        )
        strategy._closes = deque([100.0, 90.0], maxlen=2)
        strategy._atr = 1.0
        strategy._previous_close = 90.0
        strategy._previous_sma = 95.0
        strategy._previous_top = 96.0
        strategy._previous_bottom = 94.0
        signals = strategy._advance(100.0, 99.0, 100.0)
        self.assertEqual(signals, (False, True, False, False, True))

    def test_fixed_tick_stop_prices(self):
        strategy = self.make_strategy(stop_loss_ticks=50)
        self.assertEqual(strategy._stop_price(100.0, True, 0.1), 95.0)
        self.assertEqual(strategy._stop_price(100.0, False, 0.1), 105.0)

    def test_package_exports_exactly_one_strategy_pair(self):
        import strategies.keltner_channel_pullback as package

        config_types = [
            value
            for value in vars(package).values()
            if isinstance(value, type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategy_types = [
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, Strategy) and value is not Strategy
        ]
        self.assertEqual(config_types, [KeltnerChannelPullbackConfig])
        self.assertEqual(strategy_types, [KeltnerChannelPullback])

    def test_local_discovery(self):
        resolved = resolve_strategy(
            "keltner_channel_pullback", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, KeltnerChannelPullback)
        self.assertIs(resolved.config_cls, KeltnerChannelPullbackConfig)


if __name__ == "__main__":
    unittest.main()
