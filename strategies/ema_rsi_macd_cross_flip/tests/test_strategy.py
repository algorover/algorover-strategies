import unittest

from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType

from strategies.ema_rsi_macd_cross_flip import (
    EmaRsiMacdCrossFlip,
    EmaRsiMacdCrossFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaRsiMacdCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = EmaRsiMacdCrossFlip(config)
        self.assertEqual(strategy.config.ema_fast_length, 9)

    def test_advance_synthetic_bars(self):
        config = EmaRsiMacdCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ema_fast_length=3,
            ema_slow_length=5,
            rsi_length=5,
            macd_fast_length=3,
            macd_slow_length=5,
            macd_signal_length=3,
        )
        strategy = EmaRsiMacdCrossFlip(config)
        for i in range(30):
            strategy._advance(100.0 + i * 0.4, trade=False)


if __name__ == "__main__":
    unittest.main()
