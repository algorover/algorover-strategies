from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.atr_trailing_stop_cross_flip import (
    AtrTrailingStopCrossFlip,
    AtrTrailingStopCrossFlipConfig,
)


class AtrTrailingStopCrossFlipTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = AtrTrailingStopCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
        )
        self.strategy = AtrTrailingStopCrossFlip(self.config)

    def test_config_defaults(self) -> None:
        self.assertEqual(self.config.atr_key, 3.0)
        self.assertEqual(self.config.atr_period, 10)

    def test_advance_runs_without_error(self) -> None:
        bar_type = self.config.bar_type
        ts = 1_700_000_000_000_000_000
        for i in range(40):
            close = 50000.0 + i * 100.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close:.2f}"),
                high=Price.from_str(f"{close + 200:.2f}"),
                low=Price.from_str(f"{close - 200:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=ts + i * 3_600_000_000_000,
                ts_init=ts + i * 3_600_000_000_000,
            )
            result = self.strategy._advance(bar, trade=False)
            if i >= 20:
                self.assertTrue(result == (None, None) or isinstance(result, tuple))
        self.assertTrue(self.strategy._trail.initialized)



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
