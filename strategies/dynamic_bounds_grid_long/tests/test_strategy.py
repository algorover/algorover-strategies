import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_bounds_grid_long import DynamicBoundsGridLong, DynamicBoundsGridLongConfig
from strategies.dynamic_bounds_grid_long.strategy import build_grid_lines


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DynamicBoundsGridLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.142857,
        )
        strategy = DynamicBoundsGridLong(config)
        self.assertEqual(strategy.config.grid_qty, 8)

    def test_build_grid_lines(self):
        lines = build_grid_lines(100.0, 10.0, 3)
        self.assertEqual(lines, [100.0, 110.0, 120.0])


if __name__ == "__main__":
    unittest.main()
