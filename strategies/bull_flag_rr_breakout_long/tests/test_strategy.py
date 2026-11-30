import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bull_flag_rr_breakout_long import BullFlagRrBreakoutLong, BullFlagRrBreakoutLongConfig


def _bar(close: float, high: float, low: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = BullFlagRrBreakoutLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        initial_capital=100_000,
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = BullFlagRrBreakoutLong(config)
        self.assertEqual(strategy.config.flag_length, 5)

    def test_advance_synthetic_bars(self) -> None:
        config = BullFlagRrBreakoutLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        initial_capital=100_000,
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = BullFlagRrBreakoutLong(config)
        for i in range(20):
            close = 100.0 + i
            strategy._advance(_bar(close, close + 1, close - 1, i), trade=False)


if __name__ == "__main__":
    unittest.main()
