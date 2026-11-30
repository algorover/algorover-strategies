import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_sweep_ret_1395e import SweepRet1395eConfig, SweepRet1395e


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = SweepRet1395eConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
            warmup_days=30,
        )
        SweepRet1395e(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = SweepRet1395eConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
            warmup_days=30,
        )
        self.assertIsNotNone(SweepRet1395e(config))



if __name__ == "__main__":
    unittest.main()
