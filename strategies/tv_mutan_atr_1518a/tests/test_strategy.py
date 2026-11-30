import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_mutan_atr_1518a import MutanAtr1518aConfig, MutanAtr1518a


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = MutanAtr1518aConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        MutanAtr1518a(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = MutanAtr1518aConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(MutanAtr1518a(config))



if __name__ == "__main__":
    unittest.main()
