import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.fib_ema_retrace_stance_flip import FibEmaRetraceStanceFlip, FibEmaRetraceStanceFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = FibEmaRetraceStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = FibEmaRetraceStanceFlip(config)
        self.assertEqual(strategy.config.lookback, 10)

    def test_advance_synthetic_bars(self):
        config = FibEmaRetraceStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            lookback=5,
            fast_length=3,
            slow_length=5,
            warmup_days=10,
        )
        strategy = FibEmaRetraceStanceFlip(config)
        bar_type = config.bar_type
        for i in range(30):
            price = 100.0 + i * 0.4
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price:.2f}"),
                high=Price.from_str(f"{price + 2:.2f}"),
                low=Price.from_str(f"{price - 2:.2f}"),
                close=Price.from_str(f"{price + 0.3:.2f}"),
                volume=Quantity.from_str("5.0"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()
