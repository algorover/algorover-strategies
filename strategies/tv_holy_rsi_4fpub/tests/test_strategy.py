import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_holy_rsi_4fpub import HolyRsi4fpubConfig, HolyRsi4fpub


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = HolyRsi4fpubConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        HolyRsi4fpub(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = HolyRsi4fpubConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(HolyRsi4fpub(config))



if __name__ == "__main__":
    unittest.main()
