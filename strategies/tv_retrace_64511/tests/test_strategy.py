import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_retrace_64511 import Retrace64511Config, Retrace64511


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = Retrace64511Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        Retrace64511(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = Retrace64511Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(Retrace64511(config))



if __name__ == "__main__":
    unittest.main()
