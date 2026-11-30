import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ict_order_block_fair_value import IctOrderBlockFairValue, IctOrderBlockFairValueConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = IctOrderBlockFairValueConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = IctOrderBlockFairValue(config)
        self.assertEqual(strategy.config.block_length, 20)


if __name__ == "__main__":
    unittest.main()
