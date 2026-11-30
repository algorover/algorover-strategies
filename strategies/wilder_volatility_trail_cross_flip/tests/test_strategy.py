import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.wilder_volatility_trail_cross_flip import (
    WilderVolatilityTrailCrossFlip,
    WilderVolatilityTrailCrossFlipConfig,
)


class WilderVolatilityTrailCrossFlipTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = WilderVolatilityTrailCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        self.strategy = WilderVolatilityTrailCrossFlip(self.config)

    def test_config_defaults(self) -> None:
        self.assertEqual(self.config.atr_multiplier, 3.0)
        self.assertEqual(self.config.atr_length, 7)

    def test_advance_runs_without_error(self) -> None:
        bar_type = self.config.bar_type
        ts = 1_700_000_000_000_000_000
        for i in range(30):
            close = 50000.0 + i * 10.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close:.2f}"),
                high=Price.from_str(f"{close + 50:.2f}"),
                low=Price.from_str(f"{close - 50:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=ts + i * 60_000_000_000,
                ts_init=ts + i * 60_000_000_000,
            )
            self.strategy._advance(bar, trade=False)
        self.assertIsNotNone(self.strategy._ts)


if __name__ == "__main__":
    unittest.main()
