import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bull_market_rsi_ma_dip_long import BullMarketRsiMaDipLong, BullMarketRsiMaDipLongConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 10:.2f}"),
        low=Price.from_str(f"{close - 10:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = BullMarketRsiMaDipLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ma_long_length=20,
            ma_slow_length=10,
            ma_fast_length=5,
            rsi_length=14,
        )
        strategy = BullMarketRsiMaDipLong(config)
        self.assertEqual(strategy.config.rsi_buy_threshold, 35.0)

    def test_advance_numeric_path(self) -> None:
        config = BullMarketRsiMaDipLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ma_long_length=20,
            ma_slow_length=10,
            ma_fast_length=5,
            rsi_length=14,
        )
        strategy = BullMarketRsiMaDipLong(config)
        close = 100.0
        for index in range(40):
            close += 0.5 if index % 3 else -0.2
            result = strategy._advance(_bar(close, index), trade=index >= 20)
            if index >= 35:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
