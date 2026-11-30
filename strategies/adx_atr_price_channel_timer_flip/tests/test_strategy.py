import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.adx_atr_price_channel_timer_flip import (
    AdxAtrPriceChannelTimerFlip,
    AdxAtrPriceChannelTimerFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = AdxAtrPriceChannelTimerFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = AdxAtrPriceChannelTimerFlip(config)
        self.assertEqual(strategy.config.length, 20)

    def test_advance_numeric_path(self) -> None:
        config = AdxAtrPriceChannelTimerFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            length=5,
        )
        strategy = AdxAtrPriceChannelTimerFlip(config)
        bar_type = config.bar_type
        close = 100.0
        for index in range(25):
            close += 1.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.5:.2f}"),
                high=Price.from_str(f"{close + 2.0:.2f}"),
                low=Price.from_str(f"{close - 2.0:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            strategy._advance(bar, trade=False)
        self.assertEqual(len(strategy._highs), 5)


if __name__ == "__main__":
    unittest.main()
