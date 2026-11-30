import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.relative_strength_ema_vol_long import RelativeStrengthEmaVolLong, RelativeStrengthEmaVolLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = RelativeStrengthEmaVolLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            comparative_instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        strategy = RelativeStrengthEmaVolLong(config)
        self.assertEqual(strategy.config.rs_period, 50)


if __name__ == "__main__":
    unittest.main()
