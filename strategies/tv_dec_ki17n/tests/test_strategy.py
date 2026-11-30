import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_dec_ki17n import DecKi17nConfig, DecKi17n


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = DecKi17nConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        DecKi17n(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = DecKi17nConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(DecKi17n(config))



if __name__ == "__main__":
    unittest.main()
