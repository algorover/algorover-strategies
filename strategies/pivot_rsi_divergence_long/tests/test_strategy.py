import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.pivot_rsi_divergence_long import PivotRsiDivergenceLong, PivotRsiDivergenceLongConfig


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 100:.2f}"),
        low=Price.from_str(f"{close - 100:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")
        self.config = PivotRsiDivergenceLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            rsi_period=5,
            long_rsi_period=50,
        )
        self.strategy = PivotRsiDivergenceLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.rsi_period, 5)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(60):
            close += 120.0 if index % 4 == 0 else -80.0
            result = self.strategy._advance(_bar(self.bar_type, close, index), trade=False)
            self.assertIsNone(result)
        result = self.strategy._advance(_bar(self.bar_type, close, 60), trade=True)
        self.assertIsNotNone(result)
        assert result is not None
        short_rsi, long_rsi, long_entry = result
        self.assertIsInstance(short_rsi, float)
        self.assertIsInstance(long_rsi, float)
        self.assertIsInstance(long_entry, bool)


if __name__ == "__main__":
    unittest.main()
