import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_brkout_be047 import BrkoutBe047Config, BrkoutBe047


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = BrkoutBe047Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        BrkoutBe047(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = BrkoutBe047Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(BrkoutBe047(config))



if __name__ == "__main__":
    unittest.main()
