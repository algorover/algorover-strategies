import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.sma34_89_timed_cross_flip import Sma3489TimedCrossFlip, Sma3489TimedCrossFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Sma3489TimedCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = Sma3489TimedCrossFlip(config)
        self.assertEqual(strategy.config.fast_length, 34)

    def test_advance_synthetic_bars(self) -> None:
        config = Sma3489TimedCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_length=3,
            slow_length=5,
        )
        strategy = Sma3489TimedCrossFlip(config)
        price = 50000.0
        for index in range(20):
            price += 100.0 if index % 2 == 0 else -80.0
            strategy._advance(close=price)


if __name__ == "__main__":
    unittest.main()
