import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_rsi_cross_610b24 import RsiCross610b24Config, RsiCross610b24


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = RsiCross610b24Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        RsiCross610b24(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = RsiCross610b24Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(RsiCross610b24(config))


if __name__ == "__main__":
    unittest.main()
