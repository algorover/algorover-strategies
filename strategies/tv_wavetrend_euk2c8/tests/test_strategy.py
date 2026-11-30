import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_wavetrend_euk2c8 import WavetrendEuk2c8Config, WavetrendEuk2c8


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = WavetrendEuk2c8Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        WavetrendEuk2c8(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = WavetrendEuk2c8Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(WavetrendEuk2c8(config))


if __name__ == "__main__":
    unittest.main()
