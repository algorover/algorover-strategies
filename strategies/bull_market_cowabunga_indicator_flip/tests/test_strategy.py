import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bull_market_cowabunga_indicator_flip import (
    BullMarketCowabungaIndicatorFlip,
    BullMarketCowabungaIndicatorFlipConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 20:.2f}"),
        low=Price.from_str(f"{close - 20:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = BullMarketCowabungaIndicatorFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        initial_capital=100_000,
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            slow_rsi_length=20,
            slow_stoch_length=20,
            slow_stoch_k=5,
            slow_stoch_d=5,
        )
        strategy = BullMarketCowabungaIndicatorFlip(config)
        self.assertEqual(strategy.config.take_profit_pct, 1.0)

    def test_advance_numeric_path(self) -> None:
        config = BullMarketCowabungaIndicatorFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        initial_capital=100_000,
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            slow_rsi_length=20,
            slow_stoch_length=20,
            slow_stoch_k=5,
            slow_stoch_d=5,
            fast_stoch_length=10,
            fast_rsi_length=9,
            ema_slow_trend_length=30,
        )
        strategy = BullMarketCowabungaIndicatorFlip(config)
        close = 50000.0
        for index in range(80):
            close += 50.0
            strategy._advance(_bar(close, index), trade=index >= 60)


if __name__ == "__main__":
    unittest.main()
