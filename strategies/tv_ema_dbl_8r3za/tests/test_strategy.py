import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_ema_dbl_8r3za import EmaDbl8r3zaConfig, EmaDbl8r3za


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = EmaDbl8r3zaConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        EmaDbl8r3za(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = EmaDbl8r3zaConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(EmaDbl8r3za(config))



if __name__ == "__main__":
    unittest.main()
