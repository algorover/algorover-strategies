import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.smma_zlema_momentum_breakthrough_flip import (
    SmmaZlemaMomentumBreakthroughFlip,
    SmmaZlemaMomentumBreakthroughFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = SmmaZlemaMomentumBreakthroughFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = SmmaZlemaMomentumBreakthroughFlip(config)
        self.assertEqual(strategy.config.zlema_length, 14)

    def test_advance_numeric_path(self) -> None:
        config = SmmaZlemaMomentumBreakthroughFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            smma_src_length=1,
            zlema_length=3,
            smma_high_length=3,
            smma_low_length=3,
        )
        strategy = SmmaZlemaMomentumBreakthroughFlip(config)
        close = 50000.0
        for index in range(20):
            close += 10.0
            bar = Bar(
                bar_type=config.bar_type,
                open=Price.from_str(f"{close - 5:.2f}"),
                high=Price.from_str(f"{close + 20:.2f}"),
                low=Price.from_str(f"{close - 20:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("5"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            strategy._advance(bar, trade=False)
        self.assertIsNotNone(strategy._prev_mi)


if __name__ == "__main__":
    unittest.main()
