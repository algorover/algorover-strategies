import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.directional_trend_index_flip import DirectionalTrendIndexFlip, DirectionalTrendIndexFlipConfig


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
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
        self.config = DirectionalTrendIndexFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
        )
        self.strategy = DirectionalTrendIndexFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.period_r, 14)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(50):
            close += 600.0 if index % 2 else -500.0
            bar = _bar(
                self.bar_type,
                high=close + 300.0,
                low=close - 300.0,
                close=close,
                ts=index,
            )
            ready = self.strategy._advance(bar)
            if index >= 35:
                self.assertTrue(ready)

    def test_sustained_uptrend_sets_short_stance(self) -> None:
        strategy = DirectionalTrendIndexFlip(self.config)
        high = 50000.0
        for index in range(40):
            high += 500.0
            low = high - 200.0
            strategy._advance(
                _bar(self.bar_type, high=high, low=low, close=(high + low) / 2.0, ts=index),
            )
        self.assertEqual(strategy._stance, -1)


if __name__ == "__main__":
    unittest.main()
