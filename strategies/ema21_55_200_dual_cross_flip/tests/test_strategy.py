import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema21_55_200_dual_cross_flip import Ema2155200DualCrossFlip, Ema2155200DualCrossFlipConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 5:.1f}"),
        high=Price.from_str(f"{close + 10:.1f}"),
        low=Price.from_str(f"{close - 10:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("12.5"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Ema2155200DualCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.fast_length, 21)

    def test_indicator_path_warms(self) -> None:
        config = Ema2155200DualCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = Ema2155200DualCrossFlip(config)
        for i in range(260):
            close = 50000.0 + math.sin(i / 3.0) * 120.0
            long_sig, short_sig = strategy._advance(close, trade=False)
            self.assertIsInstance(long_sig, bool)
            self.assertIsInstance(short_sig, bool)


if __name__ == "__main__":
    unittest.main()
