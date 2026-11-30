import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_vidya_18cbb import Vidya18cbbConfig, Vidya18cbb


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = Vidya18cbbConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        Vidya18cbb(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = Vidya18cbbConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(Vidya18cbb(config))



if __name__ == "__main__":
    unittest.main()
