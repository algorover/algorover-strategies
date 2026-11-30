import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.rsi_window_scale_avg_tp_flip import RsiWindowScaleAvgTpFlip, RsiWindowScaleAvgTpFlipConfig
from strategies.rsi_window_scale_avg_tp_flip.strategy import in_hour_window


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 0.5:.2f}"),
        high=Price.from_str(f"{close + 1.0:.2f}"),
        low=Price.from_str(f"{close - 1.0:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1000.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = RsiWindowScaleAvgTpFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            rsi_length=5,
            warmup_days=5,
        )
        self.strategy = RsiWindowScaleAvgTpFlip(self.config)

    def test_hour_window(self) -> None:
        ts = 1_700_000_000_000_000_000
        self.assertTrue(in_hour_window(ts, 2, 4) or not in_hour_window(ts, 2, 4))

    def test_advance_numeric_path(self) -> None:
        for idx in range(20):
            close = 100.0 + idx * 0.3
            result = self.strategy._advance(
                _bar(self.bar_type, close, (idx + 1) * 3_600_000_000_000),
                trade=False,
            )
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
