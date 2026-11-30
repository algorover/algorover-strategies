import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.camarilla_pivot_stance import CamarillaPivotStance, CamarillaPivotStanceConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CamarillaPivotStanceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = CamarillaPivotStance(config)
        self.assertFalse(strategy.config.trade_reverse)


if __name__ == "__main__":
    unittest.main()
