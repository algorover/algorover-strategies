import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.rma_rsi_cross_pct_bracket_long import (
    RmaRsiCrossPctBracketLong,
    RmaRsiCrossPctBracketLongConfig,
)


class RmaRsiCrossPctBracketLongTests(unittest.TestCase):
    def setUp(self) -> None:
        self.strategy = RmaRsiCrossPctBracketLong(
            RmaRsiCrossPctBracketLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ),
        )

    def test_defaults(self) -> None:
        self.assertEqual(self.strategy.config.rsi_length, 2)
        self.assertAlmostEqual(self.strategy.config.take_profit_pct, 0.0033)

    def test_advance_runs_without_error(self) -> None:
        bar_type = self.strategy.config.bar_type
        ts = 1_700_000_000_000_000_000
        for i in range(20):
            close = 50000.0 - i * 500.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close + 100:.2f}"),
                high=Price.from_str(f"{close + 200:.2f}"),
                low=Price.from_str(f"{close - 200:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=ts + i * 86_400_000_000_000,
                ts_init=ts + i * 86_400_000_000_000,
            )
            result = self.strategy._advance(bar, trade=False)
            if i >= 5:
                self.assertTrue(result is None or isinstance(result, tuple))
        self.assertIsNotNone(self.strategy._rsi.value)


if __name__ == "__main__":
    unittest.main()
