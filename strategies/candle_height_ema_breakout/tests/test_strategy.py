import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.candle_height_ema_breakout import CandleHeightEmaBreakout, CandleHeightEmaBreakoutConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CandleHeightEmaBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = CandleHeightEmaBreakout(config)
        self.assertEqual(strategy.config.candle_count, 4)


if __name__ == "__main__":
    unittest.main()
