import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.consecutive_macd_cross_bracket import (
    ConsecutiveMacdCrossBracket,
    ConsecutiveMacdCrossBracketConfig,
)


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 200:.2f}"),
        low=Price.from_str(f"{close - 200:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = ConsecutiveMacdCrossBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            macd_fast=3,
            macd_slow=5,
            macd_signal=2,
        )
        self.strategy = ConsecutiveMacdCrossBracket(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.macd_fast, 3)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(40):
            close += 150.0 if index % 3 == 0 else -100.0
            result = self.strategy._advance(_bar(self.bar_type, close, index), trade=False)
            self.assertIsNone(result)
        result = self.strategy._advance(_bar(self.bar_type, close, 40), trade=True)
        self.assertIsNotNone(result)
        assert result is not None
        long_entry, short_entry = result
        self.assertIsInstance(long_entry, bool)
        self.assertIsInstance(short_entry, bool)


if __name__ == "__main__":
    unittest.main()
