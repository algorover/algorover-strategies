import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema21_55_prior_bar_rr_bracket import (
    Ema2155PriorBarRrBracket,
    Ema2155PriorBarRrBracketConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Ema2155PriorBarRrBracketConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = Ema2155PriorBarRrBracket(config)
        self.assertEqual(strategy.config.fast_period, 21)

    def test_advance_numeric_path(self) -> None:
        config = Ema2155PriorBarRrBracketConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_period=3,
            slow_period=5,
            stop_lookback=2,
        )
        strategy = Ema2155PriorBarRrBracket(config)
        close = 100.0
        for index in range(20):
            close += 1.0
            bar = Bar(
                bar_type=config.bar_type,
                open=Price.from_str(f"{close - 0.5:.2f}"),
                high=Price.from_str(f"{close + 1:.2f}"),
                low=Price.from_str(f"{close - 1:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            long_sig, short_sig = strategy._advance(bar, trade=True)
            if index >= 10:
                self.assertIsInstance(long_sig, bool)
                self.assertIsInstance(short_sig, bool)
        self.assertTrue(strategy._fast.initialized)


if __name__ == "__main__":
    unittest.main()
