import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.sma21_sma34_cross_long import Sma21Sma34CrossLong, Sma21Sma34CrossLongConfig


def _bar(close: float, ts: int, *, open_: float | None = None, volume: float = 100.0) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    o = open_ if open_ is not None else close - 5.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{o:.1f}"),
        high=Price.from_str(f"{close + 10:.1f}"),
        low=Price.from_str(f"{close - 10:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str(f"{volume:.1f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Sma21Sma34CrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.order_fraction, 0.3)

    def test_indicator_path_warms(self) -> None:
        config = Sma21Sma34CrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            warmup_days=5,
        )
        strategy = Sma21Sma34CrossLong(config)
        for i in range(50):
            close = 50000.0 + math.sin(i / 2.5) * 80.0
            bar = _bar(close, i + 1, volume=1000.0 + i * 10)
            strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()
