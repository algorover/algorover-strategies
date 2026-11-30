import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.time_stepped_pyramid_long import TimeSteppedPyramidLong, TimeSteppedPyramidLongConfig


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1:.2f}"),
        low=Price.from_str(f"{close - 1:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = TimeSteppedPyramidLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
        )
        self.strategy = TimeSteppedPyramidLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.max_dca_entries, 6)

    def test_advance_numeric_path(self) -> None:
        for index in range(10):
            self.strategy._advance(_bar(self.bar_type, 50000.0 + index, index), trade=False)


if __name__ == "__main__":
    unittest.main()
