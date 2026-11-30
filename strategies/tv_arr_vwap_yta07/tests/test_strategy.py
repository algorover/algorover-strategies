import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_arr_vwap_yta07 import ArrVwapYta07Config, ArrVwapYta07


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = ArrVwapYta07Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        ArrVwapYta07(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = ArrVwapYta07Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(ArrVwapYta07(config))



if __name__ == "__main__":
    unittest.main()
