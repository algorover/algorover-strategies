import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.three_rising_close_stop_long import ThreeRisingCloseStopLong, ThreeRisingCloseStopLongConfig


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 500:.2f}"),
        low=Price.from_str(f"{close - 500:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = ThreeRisingCloseStopLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
        )
        self.strategy = ThreeRisingCloseStopLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.stop_loss_pct, 11.0)

    def test_advance_numeric_path(self) -> None:
        closes = [50000.0, 50100.0, 50200.0, 50300.0, 50400.0, 50500.0]
        for index, close in enumerate(closes):
            result = self.strategy._advance(_bar(self.bar_type, close, index), trade=False)
            self.assertIsNone(result)
        result = self.strategy._advance(_bar(self.bar_type, 50600.0, 6), trade=True)
        self.assertIsNotNone(result)
        assert result is not None
        long_signal, exit_signal, low = result
        self.assertTrue(long_signal)
        self.assertFalse(exit_signal)
        self.assertIsInstance(low, float)


if __name__ == "__main__":
    unittest.main()
