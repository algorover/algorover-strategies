import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.htf_pct_threshold_breakout_flip import (
    HtfPctThresholdBreakoutFlip,
    HtfPctThresholdBreakoutFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _make_bar(
    close: float,
    *,
    day_offset: int,
    high_offset: float = 100.0,
    low_offset: float = 100.0,
) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += day_offset * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + high_offset:.2f}"),
        low=Price.from_str(f"{close - low_offset:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = HtfPctThresholdBreakoutFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = HtfPctThresholdBreakoutFlip(config)
        self.assertAlmostEqual(strategy.config.percentage_threshold, 0.0104)

    def test_advance_warmup_path(self):
        config = HtfPctThresholdBreakoutFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = HtfPctThresholdBreakoutFlip(config)
        strategy._advance(_make_bar(100000.0, day_offset=0), trade=False)
        buy, sell = strategy._advance(
            _make_bar(100000.0, day_offset=1, high_offset=5000.0, low_offset=50.0),
            trade=True,
        )
        self.assertTrue(buy)
        self.assertFalse(sell)


if __name__ == "__main__":
    unittest.main()
