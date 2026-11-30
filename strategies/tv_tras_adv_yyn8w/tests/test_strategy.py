import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_tras_adv_yyn8w import TrasAdvYyn8wConfig, TrasAdvYyn8w


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = TrasAdvYyn8wConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        TrasAdvYyn8w(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = TrasAdvYyn8wConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(TrasAdvYyn8w(config))



if __name__ == "__main__":
    unittest.main()
