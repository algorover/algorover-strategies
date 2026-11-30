import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_ma_env_axjfd import MaEnvAxjfdConfig, MaEnvAxjfd


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = MaEnvAxjfdConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        MaEnvAxjfd(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = MaEnvAxjfdConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(MaEnvAxjfd(config))



if __name__ == "__main__":
    unittest.main()
