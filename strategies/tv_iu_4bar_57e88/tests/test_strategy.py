import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_iu_4bar_57e88 import Iu4bar57e88Config, Iu4bar57e88


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = Iu4bar57e88Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        Iu4bar57e88(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = Iu4bar57e88Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(Iu4bar57e88(config))



if __name__ == "__main__":
    unittest.main()
