import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.joker_trailing_take_profit import JokerTrailingTakeProfit
from strategies.joker_trailing_take_profit import JokerTrailingTakeProfitConfig


def make_strategy(**overrides):
    """Build a strategy with source defaults and selected test overrides."""
    values = {
        "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
    }
    values.update(overrides)
    return JokerTrailingTakeProfit(JokerTrailingTakeProfitConfig(**values))


class JokerTrailingTakeProfitTests(unittest.TestCase):
    def test_source_defaults_construct(self):
        strategy = make_strategy()

        self.assertEqual(strategy.config.fast_ma_period, 23)
        self.assertEqual(strategy.config.slow_ma_period, 50)
        self.assertEqual(strategy.config.long_take_profit_pct, 0.005)
        self.assertEqual(strategy.config.short_take_profit_pct, 0.005)
        self.assertTrue(strategy.config.enable_trailing)
        self.assertEqual(strategy.config.trailing_take_profit_pct, 0.0001)

    def test_long_trailing_activates_ratchets_and_exits(self):
        strategy = make_strategy()
        strategy._set_exit_state(OrderSide.BUY, 100.0)

        self.assertFalse(strategy._take_profit_hit(OrderSide.BUY, high=100.49, low=99.0))
        self.assertFalse(strategy._take_profit_hit(OrderSide.BUY, high=101.0, low=100.995))
        self.assertEqual(strategy._trailing_extreme, 101.0)
        self.assertTrue(strategy._take_profit_hit(OrderSide.BUY, high=102.0, low=101.98))

    def test_short_trailing_activates_ratchets_and_exits(self):
        strategy = make_strategy()
        strategy._set_exit_state(OrderSide.SELL, 100.0)

        self.assertFalse(strategy._take_profit_hit(OrderSide.SELL, high=101.0, low=99.51))
        self.assertFalse(strategy._take_profit_hit(OrderSide.SELL, high=98.995, low=99.0))
        self.assertEqual(strategy._trailing_extreme, 99.0)
        self.assertTrue(strategy._take_profit_hit(OrderSide.SELL, high=98.02, low=98.0))

    def test_fixed_take_profit_preserves_direction(self):
        long_strategy = make_strategy(enable_trailing=False)
        long_strategy._set_exit_state(OrderSide.BUY, 100.0)
        self.assertFalse(long_strategy._take_profit_hit(OrderSide.BUY, high=100.49, low=90.0))
        self.assertTrue(long_strategy._take_profit_hit(OrderSide.BUY, high=100.5, low=90.0))

        short_strategy = make_strategy(enable_trailing=False)
        short_strategy._set_exit_state(OrderSide.SELL, 100.0)
        self.assertFalse(short_strategy._take_profit_hit(OrderSide.SELL, high=110.0, low=99.51))
        self.assertTrue(short_strategy._take_profit_hit(OrderSide.SELL, high=110.0, low=99.5))

    def test_invalid_period_order_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "fast_ma_period"):
            make_strategy(fast_ma_period=50, slow_ma_period=50)


if __name__ == "__main__":
    unittest.main()
