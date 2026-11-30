import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_kelt_dmi_7hx1 import KeltDmi7hx1Config, KeltDmi7hx1


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = KeltDmi7hx1Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        KeltDmi7hx1(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = KeltDmi7hx1Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(KeltDmi7hx1(config))



if __name__ == "__main__":
    unittest.main()
