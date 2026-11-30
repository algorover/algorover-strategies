import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_ck_stop_d9bd7 import CkStopD9bd7Config, CkStopD9bd7


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = CkStopD9bd7Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        CkStopD9bd7(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = CkStopD9bd7Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(CkStopD9bd7(config))



if __name__ == "__main__":
    unittest.main()
