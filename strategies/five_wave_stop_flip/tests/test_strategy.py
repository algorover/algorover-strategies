import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.five_wave_stop_flip import FiveWaveStopFlip, FiveWaveStopFlipConfig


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
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = FiveWaveStopFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            wave_length=5,
            stop_offset_bars=4,
        )
        self.strategy = FiveWaveStopFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.wave_length, 5)

    def test_advance_numeric_path(self) -> None:
        close = 100.0
        for index in range(20):
            high = close + 2.0 + index * 0.1
            low = close - 2.0
            result = self.strategy._advance(
                _bar(self.bar_type, high, low, close, index),
                trade=False,
            )
            close += 1.0
            if index >= 12:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
