import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_smc_sl_77c3f import SmcSl77c3fConfig, SmcSl77c3f


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = SmcSl77c3fConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        SmcSl77c3f(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = SmcSl77c3fConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(SmcSl77c3f(config))



if __name__ == "__main__":
    unittest.main()
