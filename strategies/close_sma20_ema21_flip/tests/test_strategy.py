import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.close_sma20_ema21_flip import CloseSma20Ema21Flip, CloseSma20Ema21FlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CloseSma20Ema21FlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CloseSma20Ema21Flip(config)
        self.assertEqual(strategy.config.sma_length, 20)


if __name__ == "__main__":
    unittest.main()
