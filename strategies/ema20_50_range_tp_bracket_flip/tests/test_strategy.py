import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema20_50_range_tp_bracket_flip import (
    Ema20_50RangeTpBracketFlip,
    Ema20_50RangeTpBracketFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = Ema20_50RangeTpBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = Ema20_50RangeTpBracketFlip(config)
        self.assertEqual(strategy.config.ema_fast_length, 20)

    def test_advance_synthetic_bars(self):
        config = Ema20_50RangeTpBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ema_fast_length=3,
            ema_slow_length=5,
            warmup_days=20,
        )
        strategy = Ema20_50RangeTpBracketFlip(config)
        bar_type = config.bar_type
        for i in range(25):
            price = 100.0 + i * 0.4
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price:.2f}"),
                high=Price.from_str(f"{price + 2:.2f}"),
                low=Price.from_str(f"{price - 2:.2f}"),
                close=Price.from_str(f"{price + 0.3:.2f}"),
                volume=Quantity.from_str("1.0"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()
