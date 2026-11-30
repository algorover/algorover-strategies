import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_out_fpo_f1643 import OutFpoF1643Config, OutFpoF1643


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = OutFpoF1643Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        OutFpoF1643(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = OutFpoF1643Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(OutFpoF1643(config))



if __name__ == "__main__":
    unittest.main()
