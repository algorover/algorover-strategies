import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.myo_ls_d_trail import MyoLsDTrail, MyoLsDTrailConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MyoLsDTrailConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        strategy = MyoLsDTrail(config)
        self.assertEqual(strategy.config.trail_sma1_long, 10)


if __name__ == "__main__":
    unittest.main()
