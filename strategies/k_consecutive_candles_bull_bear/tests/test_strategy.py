import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.k_consecutive_candles_bull_bear import KConsecutiveCandlesBullBear
from strategies.k_consecutive_candles_bull_bear import KConsecutiveCandlesBullBearConfig


class _PriceIncrement:
    def as_double(self):
        return 0.1


class _Instrument:
    price_increment = _PriceIncrement()


class StrategyTests(unittest.TestCase):
    def setUp(self):
        self.config = KConsecutiveCandlesBullBearConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.strategy = KConsecutiveCandlesBullBear(self.config)

    def test_source_defaults(self):
        self.assertEqual(self.config.long_count, 3)
        self.assertEqual(self.config.short_count, 3)
        self.assertEqual(self.config.stop_loss_ticks, 500)
        self.assertEqual(self.config.take_profit_ticks, 500)
        self.assertEqual(self.config.trailing_trigger_ticks, 200)
        self.assertEqual(self.config.trailing_pullback_pct, 50.0)

    def test_three_rising_closes_trigger_long(self):
        signals = [self.strategy._update_counts(value) for value in (100, 101, 102, 103)]
        self.assertEqual(signals[-1], (True, False))

    def test_three_falling_closes_trigger_short(self):
        signals = [self.strategy._update_counts(value) for value in (103, 102, 101, 100)]
        self.assertEqual(signals[-1], (False, True))

    def test_equal_close_resets_both_counts(self):
        for value in (100, 101, 102, 102, 103):
            signal = self.strategy._update_counts(value)
        self.assertEqual(signal, (False, False))

    def test_fixed_tick_exits_follow_position_direction(self):
        self.strategy.instrument = _Instrument()
        self.assertEqual(
            self.strategy._exit_reason(1, 100.0, 120.0, 50.0, 100.0),
            "stop_loss",
        )
        self.assertEqual(
            self.strategy._exit_reason(-1, 100.0, 120.0, 50.0, 100.0),
            "take_profit",
        )

    def test_trailing_exit_uses_source_midpoint_formula(self):
        self.strategy.instrument = _Instrument()
        self.strategy._extreme_price = 130.0
        self.assertEqual(
            self.strategy._exit_reason(1, 100.0, 130.0, 90.0, 114.0),
            "trailing_exit",
        )
        self.strategy._extreme_price = 70.0
        self.assertEqual(
            self.strategy._exit_reason(-1, 100.0, 110.0, 70.0, 86.0),
            "trailing_exit",
        )

    def test_pullback_percentage_is_bounded(self):
        with self.assertRaisesRegex(ValueError, "must be <= 100"):
            KConsecutiveCandlesBullBear(
                KConsecutiveCandlesBullBearConfig(
                    instrument_id=self.config.instrument_id,
                    bar_type=self.config.bar_type,
                    trailing_pullback_pct=101.0,
                ),
            )


if __name__ == "__main__":
    unittest.main()
