import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.fib_channel_rsi_reversal_flip import FibChannelRsiReversalFlip, FibChannelRsiReversalFlipConfig


def _bar(close: float, ts: int, *, spread: float = 100.0) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - spread / 2:.2f}"),
        high=Price.from_str(f"{close + spread / 2:.2f}"),
        low=Price.from_str(f"{close - spread / 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(500),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = FibChannelRsiReversalFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = FibChannelRsiReversalFlip(config)
        self.assertEqual(strategy.config.ma_length, 233)

    def test_advance_synthetic_bars(self):
        config = FibChannelRsiReversalFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = FibChannelRsiReversalFlip(config)
        price = 60000.0
        for i in range(260):
            price += 25 if i % 3 == 0 else -15
            strategy._advance(_bar(price, (i + 1) * 3_600_000_000_000), trade=False)


if __name__ == "__main__":
    unittest.main()
