import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.grid_martingale_long_tp import GridMartingaleLongTp, GridMartingaleLongTpConfig
from strategies.grid_martingale_long_tp.strategy import grid_level, martingale_leg_fraction


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = GridMartingaleLongTpConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = GridMartingaleLongTp(config)
        self.assertEqual(strategy.config.max_open_orders, 10)

    def test_sync_grid_synthetic_prices(self) -> None:
        config = GridMartingaleLongTpConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = GridMartingaleLongTp(config)
        price = 100000.0
        for _ in range(20):
            price -= 300.0
            strategy._sync_grid(price)

    def test_grid_level_and_martingale(self) -> None:
        level = grid_level(100000.0, 0.5)
        self.assertLess(level, 100000.0 + 1000.0)
        self.assertEqual(
            martingale_leg_fraction(2, base_fraction=0.01, multifactor=1.5, scale_from_order=2, precision=2),
            0.02,
        )
        self.assertEqual(
            martingale_leg_fraction(3, base_fraction=0.01, multifactor=1.5, scale_from_order=2, precision=2),
            0.03,
        )


if __name__ == "__main__":
    unittest.main()
