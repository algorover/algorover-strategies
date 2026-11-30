import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.cc_zero_cross_weekly_pivot_batch_tp import (
    CcZeroCrossWeeklyPivotBatchTp,
    CcZeroCrossWeeklyPivotBatchTpConfig,
)


def _bar(close: float, ts: int, spec: str = "2-HOUR") -> Bar:
    bar_type = BarType.from_str(f"BTCUSDT-PERP.BINANCE-{spec}-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 50:.1f}"),
        high=Price.from_str(f"{close + 100:.1f}"),
        low=Price.from_str(f"{close - 100:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("42.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = CcZeroCrossWeeklyPivotBatchTpConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.take_profit_pct_4, 10.0)

    def test_indicator_path_warms(self) -> None:
        config = CcZeroCrossWeeklyPivotBatchTpConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            cc_length=5,
        )
        strategy = CcZeroCrossWeeklyPivotBatchTp(config)
        strategy._update_weekly_pivot(_bar(50000.0, 1, spec="1-WEEK"))
        for i in range(25):
            close = 50000.0 + math.sin(i / 2.5) * 500.0
            strategy._advance_signal(_bar(close, i + 2), trade=False)

    def test_tracks_prior_closes_for_close1_crossover(self) -> None:
        config = CcZeroCrossWeeklyPivotBatchTpConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            cc_length=3,
        )
        strategy = CcZeroCrossWeeklyPivotBatchTp(config)
        strategy._advance_signal(_bar(100.0, 1), trade=False)
        strategy._advance_signal(_bar(101.0, 2), trade=False)
        strategy._advance_signal(_bar(102.0, 3), trade=False)
        self.assertEqual(strategy._prev_close, 102.0)
        self.assertEqual(strategy._prev_prev_close, 101.0)


if __name__ == "__main__":
    unittest.main()
