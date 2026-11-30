import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.close_sma21_cross_long import CloseSma21CrossLong, CloseSma21CrossLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CloseSma21CrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CloseSma21CrossLong(config)
        self.assertEqual(strategy.config.sma_length, 21)


if __name__ == "__main__":
    unittest.main()
