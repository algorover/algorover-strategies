import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema20_50_avg_bracket_flip import Ema2050AvgBracketFlip, Ema2050AvgBracketFlipConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 50:.1f}"),
        high=Price.from_str(f"{close + 100:.1f}"),
        low=Price.from_str(f"{close - 100:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("10"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Ema2050AvgBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = Ema2050AvgBracketFlip(config)
        self.assertEqual(strategy.config.stop_loss_pct, 0.4)

    def test_indicator_path_warms(self) -> None:
        config = Ema2050AvgBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=3,
            slow_length=5,
        )
        strategy = Ema2050AvgBracketFlip(config)
        for i in range(20):
            close = 50000.0 + math.sin(i / 2.0) * 500.0
            long_sig, short_sig = strategy._advance(close, trade=True)
            self.assertIsInstance(long_sig, bool)
            self.assertIsInstance(short_sig, bool)


if __name__ == "__main__":
    unittest.main()
