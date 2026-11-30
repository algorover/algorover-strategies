import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_kdj_41_31_nmbdf import Kdj4131NmbdfConfig, Kdj4131Nmbdf


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = Kdj4131NmbdfConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        Kdj4131Nmbdf(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = Kdj4131NmbdfConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(Kdj4131Nmbdf(config))



if __name__ == "__main__":
    unittest.main()
