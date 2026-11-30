import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.adaptive_supertrend_adx_range_flip import (
    AdaptiveSupertrendAdxRangeFlip,
    AdaptiveSupertrendAdxRangeFlipConfig,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = AdaptiveSupertrendAdxRangeFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            atr_period=5,
            ema20_period=5,
            ema50_period=8,
            adx_length=5,
            bb_length=10,
            rsi_length=5,
            initial_capital=100000,
            order_fraction=0.3,
            max_equivalent_leverage=1.0,
        )
        self.strategy = AdaptiveSupertrendAdxRangeFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.adx_threshold, 25)

    def test_advance_numeric_path(self) -> None:
        close = 60000.0
        for index in range(50):
            close += 80.0 if index % 2 else -40.0
            bar = _bar(self.bar_type, close + 120.0, close - 120.0, close, index)
            result = self.strategy._advance(bar, trade=False)
            if index >= 40:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
