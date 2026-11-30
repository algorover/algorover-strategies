from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.atr_trail_jlines_cloud_flip import (
    AtrTrailJlinesCloudFlip,
    AtrTrailJlinesCloudFlipConfig,
)


def _bar(bar_type: BarType, open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("200.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
        self.config = AtrTrailJlinesCloudFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=100000,
            order_fraction=0.3,
            jlines_short_length=10,
            jlines_long_length=15,
            atr_period=5,
        )
        self.strategy = AtrTrailJlinesCloudFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.take_profit_pct, 1.5)

    def test_advance_numeric_path(self) -> None:
        close = 60000.0
        last = None
        for index in range(60):
            close += 30.0 if index % 2 else -20.0
            self.strategy._update_tf2(close)
            bar = _bar(
                self.bar_type,
                open_=close - 10.0,
                high=close + 50.0,
                low=close - 50.0,
                close=close,
                ts=index,
            )
            last = self.strategy._advance(bar, trade=False)
        self.assertIsNotNone(last)



class ExposureSizingTest(unittest.TestCase):
    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=70001.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=70001.0,
            )

if __name__ == "__main__":
    unittest.main()
