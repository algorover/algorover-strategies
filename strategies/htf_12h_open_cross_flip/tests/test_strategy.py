import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.htf_12h_open_cross_flip import Htf12hOpenCrossFlip, Htf12hOpenCrossFlipConfig


def _bar(bar_type: BarType, open_: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{max(open_, close) + 100:.2f}"),
        low=Price.from_str(f"{min(open_, close) - 100:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.htf_type = BarType.from_str("BTCUSDT-PERP.BINANCE-12-HOUR-LAST-EXTERNAL")
        self.config = Htf12hOpenCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.strategy = Htf12hOpenCrossFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.htf_bar_spec, "12-HOUR-LAST-EXTERNAL")

    def test_advance_numeric_path(self) -> None:
        for index in range(10):
            close = 50000.0 + index * 100.0
            open_ = close - 50.0
            self.strategy._advance_htf(_bar(self.htf_type, open_, close, index), trade=False)
        long_sig, short_sig = self.strategy._advance_htf(
            _bar(self.htf_type, 50100.0, 50300.0, 10),
            trade=True,
        )
        self.assertIsInstance(long_sig, bool)
        self.assertIsInstance(short_sig, bool)


if __name__ == "__main__":
    unittest.main()
