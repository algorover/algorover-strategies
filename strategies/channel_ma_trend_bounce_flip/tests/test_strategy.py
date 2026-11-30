import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.channel_ma_trend_bounce_flip import (
    ChannelMaTrendBounceFlip,
    ChannelMaTrendBounceFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = ChannelMaTrendBounceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            channel_length=3,
            ma_length=5,
            atr_sma_length=3,
        )
        ChannelMaTrendBounceFlip(config)

    def test_advance_numeric_path(self) -> None:
        config = ChannelMaTrendBounceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            channel_length=3,
            ma_length=5,
            atr_sma_length=3,
        )
        strategy = ChannelMaTrendBounceFlip(config)
        bar_type = config.bar_type
        for i in range(20):
            close = 100.0 + (i % 5) * 0.5
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.2:.2f}"),
                high=Price.from_str(f"{close + 1.0:.2f}"),
                low=Price.from_str(f"{close - 1.0:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            result = strategy._advance(bar, trade=True)
            if result is not None:
                self.assertIn("buy", result)


if __name__ == "__main__":
    unittest.main()
