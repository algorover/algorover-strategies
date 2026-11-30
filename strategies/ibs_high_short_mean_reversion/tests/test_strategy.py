import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ibs_high_short_mean_reversion import IbsHighShortMeanReversion, IbsHighShortMeanReversionConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = IbsHighShortMeanReversionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = IbsHighShortMeanReversion(config)
        self.assertEqual(strategy.config.upper_threshold, 0.9)


if __name__ == "__main__":
    unittest.main()
