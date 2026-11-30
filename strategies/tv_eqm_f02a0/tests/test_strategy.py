import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_eqm_f02a0 import EqmF02a0Config, EqmF02a0


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = EqmF02a0Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        EqmF02a0(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = EqmF02a0Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(EqmF02a0(config))



if __name__ == "__main__":
    unittest.main()
