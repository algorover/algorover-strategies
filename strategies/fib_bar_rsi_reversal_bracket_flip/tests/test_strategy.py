import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.fib_bar_rsi_reversal_bracket_flip import (
    FibBarRsiReversalBracketFlip,
    FibBarRsiReversalBracketFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = FibBarRsiReversalBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = FibBarRsiReversalBracketFlip(config)
        self.assertEqual(strategy.config.fibonacci_level, 0.618)

    def test_advance_numeric_path(self) -> None:
        config = FibBarRsiReversalBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            rsi_length=5,
        )
        strategy = FibBarRsiReversalBracketFlip(config)
        bar_type = config.bar_type
        close = 50000.0
        for index in range(2160):
            close += (-1.0) ** index * 50.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 10:.2f}"),
                high=Price.from_str(f"{close + 100:.2f}"),
                low=Price.from_str(f"{close - 100:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("5"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            long_sig, short_sig = strategy._advance(bar, trade=True)
            self.assertIsInstance(long_sig, bool)
            self.assertIsInstance(short_sig, bool)
        self.assertTrue(strategy._rsi.initialized)


if __name__ == "__main__":
    unittest.main()
