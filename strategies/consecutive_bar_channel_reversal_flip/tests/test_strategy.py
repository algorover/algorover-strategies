import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.consecutive_bar_channel_reversal_flip import (
    ConsecutiveBarChannelReversalFlip,
    ConsecutiveBarChannelReversalFlipConfig,
)


def _bar(close: float, high: float, low: float, ts: int, volume: int = 100) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(volume),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = ConsecutiveBarChannelReversalFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = ConsecutiveBarChannelReversalFlip(config)
        self.assertEqual(strategy.config.channel_length, 3)

    def test_advance_synthetic_bars(self):
        config = ConsecutiveBarChannelReversalFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = ConsecutiveBarChannelReversalFlip(config)
        price = 50000.0
        for i in range(80):
            p = price + i * 10.0
            strategy._advance(_bar(p, p + 50, p - 50, i + 1, volume=100 + i), trade=False)


if __name__ == "__main__":
    unittest.main()
