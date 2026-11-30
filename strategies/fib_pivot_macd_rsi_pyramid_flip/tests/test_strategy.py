import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.fib_pivot_macd_rsi_pyramid_flip import FibPivotMacdRsiPyramidFlip, FibPivotMacdRsiPyramidFlipConfig
from strategies.fib_pivot_macd_rsi_pyramid_flip.signals import crossed_over, fib_price


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 1:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1000.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = FibPivotMacdRsiPyramidFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            pivot_length=5,
            rsi_length=5,
            macd_fast=3,
            macd_slow=5,
            macd_signal=3,
            warmup_days=5,
        )
        self.strategy = FibPivotMacdRsiPyramidFlip(self.config)

    def test_crossed_over(self) -> None:
        self.assertTrue(crossed_over(98.0, 100.0, 101.0, 100.0))

    def test_fib_price(self) -> None:
        self.assertEqual(fib_price(110.0, 100.0, 0.5), 105.0)

    def test_advance_numeric_path(self) -> None:
        for idx in range(25):
            close = 100.0 + idx * 0.5
            result = self.strategy._advance(
                _bar(self.bar_type, close, (idx + 1) * 86_400_000_000_000),
                trade=False,
            )
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
