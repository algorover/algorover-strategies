import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema21_double_smooth_cross_flip import (
    Ema21DoubleSmoothCrossFlip,
    Ema21DoubleSmoothCrossFlipConfig,
)


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = Ema21DoubleSmoothCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_close_length=5,
            ema_smooth_length=5,
        )
        self.strategy = Ema21DoubleSmoothCrossFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.order_fraction, 0.3)

    def test_advance_numeric_path(self) -> None:
        close = 60000.0
        for index in range(20):
            close += 100.0
            bar = _bar(self.bar_type, close, index + 1)
            self.strategy._advance(bar, trade=True)


if __name__ == "__main__":
    unittest.main()
