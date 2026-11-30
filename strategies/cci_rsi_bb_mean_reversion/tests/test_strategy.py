import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.cci_rsi_bb_mean_reversion import CciRsiBbMeanReversion, CciRsiBbMeanReversionConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CciRsiBbMeanReversionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = CciRsiBbMeanReversion(config)
        self.assertEqual(strategy.config.entry_distance, 3)


if __name__ == "__main__":
    unittest.main()
