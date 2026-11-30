from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.cci_rsi_kc_trend_filter.strategy import CciRsiKcTrendFilter
from strategies.cci_rsi_kc_trend_filter.strategy import CciRsiKcTrendFilterConfig


class StrategyTests(unittest.TestCase):
    def make_strategy(self, **overrides) -> CciRsiKcTrendFilter:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        }
        values.update(overrides)
        return CciRsiKcTrendFilter(CciRsiKcTrendFilterConfig(**values))

    def test_fmz_defaults_construct(self):
        strategy = self.make_strategy()
        self.assertEqual(strategy.config.kc_length, 30)
        self.assertEqual(strategy.config.cci_length, 5)
        self.assertEqual(strategy.config.rsi_oversold, 60.0)
        self.assertEqual(strategy.config.order_notional, 50000.0)

    def test_cci_uses_close_source(self):
        strategy = self.make_strategy(cci_length=5)
        strategy._closes.extend([10.0, 10.0, 10.0, 10.0, 8.0])
        self.assertAlmostEqual(strategy._cci(), -166.6666666667)

    def test_wilder_rsi_initialization_and_update(self):
        strategy = self.make_strategy(rsi_period=3)
        previous = 10.0
        for close in [11.0, 10.0, 12.0]:
            strategy._update_rsi(close, previous)
            previous = close
        self.assertAlmostEqual(strategy._rsi(), 75.0)
        strategy._update_rsi(11.0, previous)
        self.assertAlmostEqual(strategy._rsi(), 54.5454545455)

    def test_trend_filter_direction(self):
        normal = self.make_strategy(trend_filter_method="Normal")
        reversed_filter = self.make_strategy(trend_filter_method="Reversed")
        self.assertEqual(normal._trend_permissions(11.0, 10.0), (True, False))
        self.assertEqual(reversed_filter._trend_permissions(11.0, 10.0), (False, True))

    def test_disabled_trend_filter_does_not_require_ma(self):
        strategy = self.make_strategy(ma_type="OFF", trend_filter_method="OFF")
        self.assertEqual(strategy._trend_permissions(10.0, None), (True, True))

    def test_invalid_filter_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "ma_type is unsupported"):
            self.make_strategy(ma_type="UNKNOWN")


if __name__ == "__main__":
    unittest.main()
