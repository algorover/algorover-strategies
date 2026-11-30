import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.jma_capissmo_slope_long import JmaCapissmoSlopeLong, JmaCapissmoSlopeLongConfig


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    px = f"{close:.2f}"
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(px),
        high=Price.from_str(f"{close + 1:.2f}"),
        low=Price.from_str(f"{close - 1:.2f}"),
        close=Price.from_str(px),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = JmaCapissmoSlopeLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ma_length=10,
            jma_power=2,
        )
        self.strategy = JmaCapissmoSlopeLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.ma_length, 10)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(25):
            close += 10.0
            result = self.strategy._advance(close, trade=False)
            if index >= 12:
                self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
