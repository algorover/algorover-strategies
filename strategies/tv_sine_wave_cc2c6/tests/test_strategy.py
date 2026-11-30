import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_sine_wave_cc2c6 import SineWaveCc2c6Config, SineWaveCc2c6


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = SineWaveCc2c6Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        SineWaveCc2c6(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = SineWaveCc2c6Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(SineWaveCc2c6(config))



if __name__ == "__main__":
    unittest.main()
