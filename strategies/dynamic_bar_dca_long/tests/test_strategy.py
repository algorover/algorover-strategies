import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_bar_dca_long import DynamicBarDcaLong, DynamicBarDcaLongConfig
from strategies.dynamic_bar_dca_long.strategy import adjusted_allocation_pct


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DynamicBarDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.08,
        )
        strategy = DynamicBarDcaLong(config)
        self.assertEqual(strategy.config.dca_allocation_pct, 10.0)

    def test_allocation_on_down_bar(self):
        pct = adjusted_allocation_pct(close=98.0, prev_close=100.0, base_pct=10.0)
        self.assertAlmostEqual(pct, 8.0)

    def test_allocation_on_up_bar(self):
        pct = adjusted_allocation_pct(close=102.0, prev_close=100.0, base_pct=10.0)
        self.assertAlmostEqual(pct, 8.0)


if __name__ == "__main__":
    unittest.main()
