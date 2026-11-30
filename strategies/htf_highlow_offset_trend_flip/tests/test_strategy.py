import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.htf_highlow_offset_trend_flip import (
    HtfHighlowOffsetTrendFlip,
    HtfHighlowOffsetTrendFlipConfig,
)


def _bar(bar_type: BarType, high: float, low: float, ts: int) -> Bar:
    mid = (high + low) / 2.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{mid:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{mid + 0.5:.2f}"),
        volume=Quantity.from_str("1.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = HtfHighlowOffsetTrendFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = HtfHighlowOffsetTrendFlip(config)
        self.assertEqual(strategy.config.htf_bar_spec, "1-MONTH-LAST-EXTERNAL")

    def test_advance_synthetic_bars(self):
        config = HtfHighlowOffsetTrendFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = HtfHighlowOffsetTrendFlip(config)
        daily = config.bar_type
        monthly = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MONTH-LAST-EXTERNAL")
        strategy._advance_htf(_bar(monthly, 110.0, 90.0, 1))
        strategy._advance_htf(_bar(monthly, 120.0, 95.0, 2))
        strategy._advance(_bar(daily, 115.0, 105.0, 3), trade=False)


if __name__ == "__main__":
    unittest.main()
