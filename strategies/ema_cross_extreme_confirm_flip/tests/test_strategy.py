import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_cross_extreme_confirm_flip import (
    EmaCrossExtremeConfirmFlip,
    EmaCrossExtremeConfirmFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaCrossExtremeConfirmFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = EmaCrossExtremeConfirmFlip(config)
        self.assertEqual(strategy.config.extreme_lookback, 10)

    def test_advance_synthetic_bars(self):
        config = EmaCrossExtremeConfirmFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_length=3,
            slow_length=5,
            extreme_lookback=5,
            warmup_days=10,
        )
        strategy = EmaCrossExtremeConfirmFlip(config)
        bar_type = config.bar_type
        for i in range(25):
            price = 100.0 + i * 0.5
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price:.2f}"),
                high=Price.from_str(f"{price + 1:.2f}"),
                low=Price.from_str(f"{price - 1:.2f}"),
                close=Price.from_str(f"{price + 0.2:.2f}"),
                volume=Quantity.from_str("1.0"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            strategy._advance(bar, trade=True)


if __name__ == "__main__":
    unittest.main()
