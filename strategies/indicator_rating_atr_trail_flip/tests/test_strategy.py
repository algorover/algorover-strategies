import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.indicator_rating_atr_trail_flip import (
    IndicatorRatingAtrTrailFlip,
    IndicatorRatingAtrTrailFlipConfig,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("600.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = IndicatorRatingAtrTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            warmup_days=250,
        )
        self.strategy = IndicatorRatingAtrTrailFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.strong_bound, 0.5)

    def test_advance_numeric_path(self) -> None:
        close = 30000.0
        for index in range(650):
            close += 50.0 if index % 6 == 0 else -15.0
            bar = _bar(
                self.bar_type,
                high=close + 500.0,
                low=close - 500.0,
                close=close,
                ts=index,
            )
            result = self.strategy._advance(bar, trade=False)
            if index >= 630:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
