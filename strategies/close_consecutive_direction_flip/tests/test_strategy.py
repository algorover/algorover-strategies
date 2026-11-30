import math
import unittest

from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType

from strategies.close_consecutive_direction_flip import (
    CloseConsecutiveDirectionFlip,
    CloseConsecutiveDirectionFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = CloseConsecutiveDirectionFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.consecutive_bars, 4)

    def test_indicator_path_warms(self) -> None:
        config = CloseConsecutiveDirectionFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            consecutive_bars=3,
        )
        strategy = CloseConsecutiveDirectionFlip(config)
        for i in range(20):
            close = 50000.0 + math.sin(i / 2.0) * 500.0
            long_sig, short_sig = strategy._advance(close, trade=False)
            self.assertIsInstance(long_sig, bool)
            self.assertIsInstance(short_sig, bool)


if __name__ == "__main__":
    unittest.main()
