import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.sma20_50_200_filter_cross_long import Sma2050200FilterCrossLong, Sma2050200FilterCrossLongConfig


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 10:.2f}"),
        low=Price.from_str(f"{close - 10:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = Sma2050200FilterCrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type, fast_length=5, medium_length=8, slow_length=12,
        )
        self.strategy = Sma2050200FilterCrossLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.order_fraction, 0.3)

    def test_advance_numeric_path(self) -> None:
        close = 60000.0
        for index in range(12 + 10):
            close += 150.0
            enter_long, close_long = self.strategy._advance(close, trade=True)


if __name__ == "__main__":
    unittest.main()
