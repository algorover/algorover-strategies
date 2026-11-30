import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.daily_engulfing_flip import DailyEngulfingFlip, DailyEngulfingFlipConfig


def _bar(bar_type: BarType, open_px: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1000.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = DailyEngulfingFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
        )
        self.strategy = DailyEngulfingFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.order_fraction, 0.30)

    def test_advance_numeric_path(self) -> None:
        bars = [
            _bar(self.bar_type, 100.0, 102.0, 98.0, 99.0, 1),
            _bar(self.bar_type, 97.0, 105.0, 96.0, 104.0, 2),
        ]
        for bar in bars:
            result = self.strategy._advance(bar=bar, trade=False)
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
