import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.consecutive_candle_color_timed_flip import (
    ConsecutiveCandleColorTimedFlip,
    ConsecutiveCandleColorTimedFlipConfig,
)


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
        self.config = ConsecutiveCandleColorTimedFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            num_candles_to_check=3,
        )
        self.strategy = ConsecutiveCandleColorTimedFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.num_candles_to_exit, 2)

    def test_advance_numeric_path(self) -> None:
        bars = [
            _bar(self.bar_type, 100.0, 102.0, 99.0, 101.0, 1),
            _bar(self.bar_type, 101.0, 103.0, 100.0, 102.0, 2),
            _bar(self.bar_type, 102.0, 104.0, 101.0, 103.0, 3),
            _bar(self.bar_type, 103.0, 105.0, 102.0, 104.0, 4),
        ]
        for bar in bars:
            result = self.strategy._advance(bar, trade=True)
            self.assertIsNotNone(result)

    def test_five_green_triggers_long(self) -> None:
        config = ConsecutiveCandleColorTimedFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            num_candles_to_check=5,
        )
        strategy = ConsecutiveCandleColorTimedFlip(config)
        for i in range(5):
            result = strategy._advance(
                _bar(self.bar_type, 100.0 + i, 102.0 + i, 99.0 + i, 101.0 + i, i + 1),
                trade=True,
            )
        assert result is not None
        self.assertTrue(result["enter_long"])


if __name__ == "__main__":
    unittest.main()
