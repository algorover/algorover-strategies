import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.etf_three_day_narrow_reversion_long import (
    EtfThreeDayNarrowReversionLong,
    EtfThreeDayNarrowReversionLongConfig,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    open_ = close
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{max(high, open_, close):.2f}"),
        low=Price.from_str(f"{min(low, open_, close):.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = EtfThreeDayNarrowReversionLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            trend_ema_length=20,
            entry_ema_length=5,
            exit_ema_length=5,
        )
        self.strategy = EtfThreeDayNarrowReversionLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.entry_ema_length, 5)

    def test_advance_numeric_path(self) -> None:
        close = 60000.0
        for index in range(40):
            close -= 50.0
            high = close + 30.0
            low = close - 30.0 - index * 2.0
            bar = _bar(self.bar_type, high=high, low=low, close=close, ts=index)
            result = self.strategy._advance(bar, trade=False)
            if index >= 25:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
