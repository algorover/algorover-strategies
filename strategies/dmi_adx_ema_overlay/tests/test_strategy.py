import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dmi_adx_ema_overlay import DmiAdxEmaOverlay, DmiAdxEmaOverlayConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DmiAdxEmaOverlayConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        strategy = DmiAdxEmaOverlay(config)
        self.assertEqual(strategy.config.adx_buy_min, 20.0)


if __name__ == "__main__":
    unittest.main()
