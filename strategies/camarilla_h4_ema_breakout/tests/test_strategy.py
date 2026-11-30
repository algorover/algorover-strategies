import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.camarilla_h4_ema_breakout import CamarillaH4EmaBreakout, CamarillaH4EmaBreakoutConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CamarillaH4EmaBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = CamarillaH4EmaBreakout(config)
        self.assertEqual(strategy.config.ema_period, 8)


if __name__ == "__main__":
    unittest.main()
