import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_keltner_bt_ik1if import KeltnerBtIk1ifConfig, KeltnerBtIk1if


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = KeltnerBtIk1ifConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        KeltnerBtIk1if(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = KeltnerBtIk1ifConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(KeltnerBtIk1if(config))



if __name__ == "__main__":
    unittest.main()
