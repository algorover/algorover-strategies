import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.daily_candle_color_flip import DailyCandleColorFlip, DailyCandleColorFlipConfig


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
        self.config = DailyCandleColorFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
        )
        self.strategy = DailyCandleColorFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.stop_loss_open_factor, 0.001)

    def test_advance_numeric_path(self) -> None:
        bars = [
            _bar(self.bar_type, 100.0, 102.0, 98.0, 101.0, 1),
            _bar(self.bar_type, 101.0, 105.0, 100.0, 104.0, 2),
            _bar(self.bar_type, 104.0, 106.0, 103.0, 103.0, 3),
        ]
        for bar in bars:
            result = self.strategy._advance(bar, trade=False)
            self.assertIsNone(result)

    def test_stop_uses_signal_day_open(self) -> None:
        self.strategy._advance(
            _bar(self.bar_type, 100.0, 102.0, 98.0, 101.0, 1),
            trade=False,
        )
        result = self.strategy._advance(
            _bar(self.bar_type, 101.0, 105.0, 100.0, 104.0, 2),
            trade=True,
        )
        assert result is not None
        buy_sig, _, signal_day_open = result
        self.assertTrue(buy_sig)
        self.assertEqual(signal_day_open, 100.0)


if __name__ == "__main__":
    unittest.main()
