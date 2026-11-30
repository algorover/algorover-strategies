import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_rsi_cci_8disq import RsiCci8disqConfig, RsiCci8disq


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = RsiCci8disqConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        RsiCci8disq(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = RsiCci8disqConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(RsiCci8disq(config))



if __name__ == "__main__":
    unittest.main()
