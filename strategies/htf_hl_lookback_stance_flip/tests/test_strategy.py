import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.htf_hl_lookback_stance_flip import (
    HtfHlLookbackStanceFlip,
    HtfHlLookbackStanceFlipConfig,
)


def _bar(high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.1f}"),
        high=Price.from_str(f"{high:.1f}"),
        low=Price.from_str(f"{low:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("10"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_defaults(self) -> None:
        config = HtfHlLookbackStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.lookback, 1)

    def test_advance_sticky_stance(self) -> None:
        strategy = HtfHlLookbackStanceFlip(
            HtfHlLookbackStanceFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            )
        )
        bars = [
            (110.0, 90.0, 100.0),
            (105.0, 95.0, 102.0),
            (108.0, 96.0, 101.0),
        ]
        signal = None
        for idx, (high, low, close) in enumerate(bars):
            signal = strategy._advance(_bar(high, low, close, idx + 1), trade=True)
        self.assertEqual(signal, 1)


if __name__ == "__main__":
    unittest.main()
