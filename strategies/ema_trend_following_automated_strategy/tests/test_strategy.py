from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_trend_following_automated_strategy import EmaTrendFollowingStrategy
from strategies.ema_trend_following_automated_strategy import EmaTrendFollowingStrategyConfig


class StubEma:
    """Expose deterministic compiled-indicator behavior for signal tests."""

    def __init__(self, values: list[float]) -> None:
        self._values = iter(values)
        self.value = 0.0
        self.initialized = True

    def update_raw(self, value: float) -> None:
        self.value = next(self._values)


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = EmaTrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.strategy = EmaTrendFollowingStrategy(self.config)

    def test_source_defaults_are_preserved(self) -> None:
        self.assertEqual(self.config.ema_length, 50)
        self.assertEqual(self.config.risk_percentage, 1.0)
        self.assertEqual(self.config.stop_loss_pips, 5.0)
        self.assertEqual(self.config.take_profit_pips, 20.0)
        self.assertEqual(self.config.lookback_bars, 10)
        self.assertEqual(self.config.warmup_days, 50)

    def test_cross_above_submits_source_buy_stop_limit_prices(self) -> None:
        self.strategy.ema = StubEma([101.0] * 10 + [100.0])
        for index in range(9):
            self.assertIsNone(
                self.strategy._advance(102.0 + index, 98.0, 100.0, 0.1, 1000.0),
            )
        self.assertIsNone(self.strategy._advance(110.0, 98.0, 100.0, 0.1, 1000.0))
        signal = self.strategy._advance(111.0, 99.0, 101.0, 0.1, 1000.0)

        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.side, OrderSide.BUY)
        self.assertAlmostEqual(signal.trigger_price, 111.5)
        self.assertAlmostEqual(signal.limit_price, 103.0)
        self.assertEqual(signal.quantity, 1)

    def test_cross_below_submits_source_sell_stop_limit_prices(self) -> None:
        self.strategy.ema = StubEma([99.0] * 10 + [100.0])
        for index in range(9):
            self.assertIsNone(
                self.strategy._advance(102.0, 90.0 - index, 100.0, 0.1, 1000.0),
            )
        self.assertIsNone(self.strategy._advance(102.0, 82.0, 100.0, 0.1, 1000.0))
        signal = self.strategy._advance(101.0, 81.0, 99.0, 0.1, 1000.0)

        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.side, OrderSide.SELL)
        self.assertAlmostEqual(signal.trigger_price, 80.5)
        self.assertAlmostEqual(signal.limit_price, 97.0)
        self.assertEqual(signal.quantity, 1)

    def test_no_signal_without_a_cross(self) -> None:
        self.strategy.ema = StubEma([99.0] * 10 + [100.0])
        for _ in range(10):
            self.strategy._advance(102.0, 98.0, 101.0, 0.1, 1000.0)
        self.assertIsNone(self.strategy._advance(103.0, 99.0, 102.0, 0.1, 1000.0))

    def test_source_sizing_is_clamped_to_one_for_negative_distance(self) -> None:
        self.assertEqual(self.strategy._source_quantity(1000.0, -10.0), 1)


if __name__ == "__main__":
    unittest.main()
