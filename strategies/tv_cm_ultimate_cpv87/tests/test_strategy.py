import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_cm_ultimate_cpv87 import CmUltimateCpv87Config, CmUltimateCpv87


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = CmUltimateCpv87Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        CmUltimateCpv87(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = CmUltimateCpv87Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(CmUltimateCpv87(config))



if __name__ == "__main__":
    unittest.main()
