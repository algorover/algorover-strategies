import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.heikin_ashi_trend import HeikinAshiTrend
from strategies.heikin_ashi_trend import HeikinAshiTrendConfig
from strategies.heikin_ashi_trend.strategy import _next_heikin_ashi
from strategies.heikin_ashi_trend.strategy import _trend_is_long


class HeikinAshiTests(unittest.TestCase):
    def test_first_bar_uses_source_open_and_close(self):
        self.assertEqual(
            _next_heikin_ashi(10.0, 14.0, 8.0, 12.0, None, None),
            (11.0, 11.0),
        )

    def test_later_open_uses_previous_heikin_values(self):
        self.assertEqual(
            _next_heikin_ashi(12.0, 18.0, 10.0, 16.0, 11.0, 13.0),
            (12.0, 14.0),
        )

    def test_trend_preserves_source_direction_and_tie_behavior(self):
        self.assertTrue(_trend_is_long(10.0, 11.0))
        self.assertTrue(_trend_is_long(10.0, 10.0))
        self.assertFalse(_trend_is_long(10.0, 9.0))


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self):
        config = HeikinAshiTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        strategy = HeikinAshiTrend(config)
        self.assertEqual(
            (
                strategy.config.ema_period,
                strategy.config.ema_smoothing_period,
                strategy.config.order_fraction,
                strategy.config.warmup_days,
            ),
            (77, 21, 0.639393, 21),
        )

    def test_package_exports_exactly_one_strategy_pair(self):
        import strategies.heikin_ashi_trend as package

        self.assertEqual(
            package.__all__,
            ["HeikinAshiTrend", "HeikinAshiTrendConfig"],
        )


if __name__ == "__main__":
    unittest.main()
