import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bull_market_ema_cross_flip import BullMarketEmaCrossFlip, BullMarketEmaCrossFlipConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 5:.2f}"),
        low=Price.from_str(f"{close - 5:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = BullMarketEmaCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        initial_capital=100_000,
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_fast_length=5,
            ema_slow_length=10,
        )
        strategy = BullMarketEmaCrossFlip(config)
        self.assertTrue(strategy.config.allow_short)

    def test_advance_numeric_path(self) -> None:
        config = BullMarketEmaCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        initial_capital=100_000,
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_fast_length=5,
            ema_slow_length=10,
        )
        strategy = BullMarketEmaCrossFlip(config)
        close = 100.0
        for index in range(30):
            close += 2.0 if index < 15 else -1.0
            result = strategy._advance(_bar(close, index), trade=index >= 12)
            if index >= 20:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
