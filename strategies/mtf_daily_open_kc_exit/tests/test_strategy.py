import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.mtf_daily_open_kc_exit import MtfDailyOpenKcExit, MtfDailyOpenKcExitConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MtfDailyOpenKcExitConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = MtfDailyOpenKcExit(config)
        self.assertEqual(strategy.config.kc_length, 20)


if __name__ == "__main__":
    unittest.main()
