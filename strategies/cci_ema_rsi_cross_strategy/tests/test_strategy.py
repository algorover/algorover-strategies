from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.cci_ema_rsi_cross_strategy import CciEmaRsiCrossStrategy
from strategies.cci_ema_rsi_cross_strategy import CciEmaRsiCrossStrategyConfig


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = CciEmaRsiCrossStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.strategy = CciEmaRsiCrossStrategy(self.config)

    def test_source_defaults_are_preserved(self) -> None:
        self.assertEqual(self.config.fast_ema_period, 9)
        self.assertEqual(self.config.slow_ema_period, 20)
        self.assertEqual(self.config.fast_rsi_period, 9)
        self.assertEqual(self.config.slow_rsi_period, 20)
        self.assertEqual(self.config.cci_period, 20)
        self.assertEqual(self.config.cci_cutoff, 50.0)
        self.assertEqual(self.config.trail_offset, 0.67)

    def test_cci_uses_typical_price_and_mean_deviation(self) -> None:
        self.strategy._typical_prices.extend(float(value) for value in range(1, 21))
        self.assertAlmostEqual(self.strategy._cci(), 126.66666666666667)

    def test_flat_typical_prices_produce_zero_cci(self) -> None:
        self.strategy._typical_prices.extend([100.0] * 20)
        self.assertEqual(self.strategy._cci(), 0.0)

    def test_trailing_stops_only_tighten_while_positions_remain_open(self) -> None:
        for value in range(1, 25):
            self.strategy.fast_ema.update_raw(float(value))
            self.strategy.slow_ema.update_raw(float(value))
        self.strategy._update_trailing_stops(is_long=True, is_short=False)
        first_stop = self.strategy._long_stop
        for _ in range(10):
            self.strategy.fast_ema.update_raw(1.0)
            self.strategy.slow_ema.update_raw(1.0)
        self.strategy._update_trailing_stops(is_long=True, is_short=False)
        self.assertEqual(self.strategy._long_stop, first_stop)

    def test_order_fraction_above_one_is_rejected(self) -> None:
        config = CciEmaRsiCrossStrategyConfig(
            instrument_id=self.config.instrument_id,
            bar_type=self.config.bar_type,
            order_fraction=1.01,
        )
        with self.assertRaisesRegex(ValueError, "order_fraction must be <= 1"):
            CciEmaRsiCrossStrategy(config)


if __name__ == "__main__":
    unittest.main()
