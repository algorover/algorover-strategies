import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.w_pattern_volume_sma_flip import (
    WPatternVolumeSmaFlip,
    WPatternVolumeSmaFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = WPatternVolumeSmaFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = WPatternVolumeSmaFlip(config)
        self.assertEqual(strategy.config.volume_multiplier, 2)

    def test_advance_numeric_path(self) -> None:
        config = WPatternVolumeSmaFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_ma_length=3,
            slow_ma_length=5,
            volume_ma_length=3,
            signal_fast_length=3,
            signal_slow_length=5,
        )
        strategy = WPatternVolumeSmaFlip(config)
        bar_type = config.bar_type
        close = 100.0
        for index in range(35):
            close += 0.3
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.1:.2f}"),
                high=Price.from_str(f"{close + 0.2:.2f}"),
                low=Price.from_str(f"{close - 0.2:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str(str(10 + index)),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = strategy._advance(bar, trade=False)
            if index > 10:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
