import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.imacd_ichimoku_ema_tree import ImacdIchimokuEmaTree, ImacdIchimokuEmaTreeConfig


def _bar(bar_type: BarType, open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL")
        self.config = ImacdIchimokuEmaTreeConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            length_ma=10,
            conversion_periods=5,
            base_periods=10,
            leading_span_b_periods=12,
            displacement=10,
            ema_length=10,
        )
        self.strategy = ImacdIchimokuEmaTree(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.ema_length, 10)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        last = None
        for index in range(120):
            close += 20.0 if index % 2 else -15.0
            bar = _bar(
                self.bar_type,
                open_=close - 10.0,
                high=close + 80.0,
                low=close - 80.0,
                close=close,
                ts=index,
            )
            last = self.strategy._advance(bar, trade=False)
        self.assertIsNotNone(last)


if __name__ == "__main__":
    unittest.main()
