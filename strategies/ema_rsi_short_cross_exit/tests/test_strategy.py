import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_rsi_short_cross_exit import EmaRsiShortCrossExit, EmaRsiShortCrossExitConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 50:.1f}"),
        high=Price.from_str(f"{close + 100:.1f}"),
        low=Price.from_str(f"{close - 100:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("88.2"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaRsiShortCrossExitConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        EmaRsiShortCrossExit(config)

    def test_indicator_path_warms(self):
        config = EmaRsiShortCrossExitConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_length=5,
            slow_length=8,
            exit_slow_length=12,
            exit_fast_length=10,
            rsi_length=5,
        )
        strategy = EmaRsiShortCrossExit(config)
        for i in range(20):
            close = 50000.0 + math.sin(i / 2.0) * 800.0
            strategy._advance(_bar(close, i + 1), trade=False)


if __name__ == "__main__":
    unittest.main()
