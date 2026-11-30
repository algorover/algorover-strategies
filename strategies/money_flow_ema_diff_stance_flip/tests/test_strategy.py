import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.money_flow_ema_diff_stance_flip import (
    MoneyFlowEmaDiffStanceFlip,
    MoneyFlowEmaDiffStanceFlipConfig,
)


def _bar(bar_type: BarType, open_: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{max(open_, close) + 100:.2f}"),
        low=Price.from_str(f"{min(open_, close) - 100:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1000.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = MoneyFlowEmaDiffStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
        )
        self.strategy = MoneyFlowEmaDiffStanceFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.fast_period, 9)
        self.assertEqual(self.config.slow_period, 30)

    def test_advance_numeric_path(self) -> None:
        for index in range(40):
            close = 50000.0 + index * 50.0
            open_ = close - 100.0
            self.strategy._advance(_bar(self.bar_type, open_, close, index), trade=False)
        pos = self.strategy._advance(_bar(self.bar_type, 52000.0, 52500.0, 40), trade=True)
        self.assertIn(pos, (-1, 0, 1, None))


if __name__ == "__main__":
    unittest.main()
