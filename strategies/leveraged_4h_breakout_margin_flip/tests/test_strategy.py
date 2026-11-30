import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.leveraged_4h_breakout_margin_flip import (
    Leveraged4hBreakoutMarginFlip,
    Leveraged4hBreakoutMarginFlipConfig,
)


def _bar(bar_type: BarType, open_: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{max(open_, close) + 50:.2f}"),
        low=Price.from_str(f"{min(open_, close) - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
        self.config = Leveraged4hBreakoutMarginFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
        )
        self.strategy = Leveraged4hBreakoutMarginFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.margin_call_equity, 25000.0)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        bar_count = min(3000, self.config.warmup_days * 6)
        for index in range(bar_count):
            open_ = close - 100.0
            close += (index % 7 - 3) * 80.0
            self.strategy._advance(_bar(self.bar_type, open_, close, index), trade=False)


if __name__ == "__main__":
    unittest.main()
