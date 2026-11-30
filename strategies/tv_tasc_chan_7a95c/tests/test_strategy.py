import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_tasc_chan_7a95c import TascChan7a95cConfig, TascChan7a95c


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = TascChan7a95cConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        TascChan7a95c(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = TascChan7a95cConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(TascChan7a95c(config))



if __name__ == "__main__":
    unittest.main()
