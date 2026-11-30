import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.multi_factor_div_pyramid_long import (
    MultiFactorDivPyramidLong,
    MultiFactorDivPyramidLongConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MultiFactorDivPyramidLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = MultiFactorDivPyramidLong(config)
        self.assertEqual(strategy.config.take_profit_pct, 1.0)


if __name__ == "__main__":
    unittest.main()
