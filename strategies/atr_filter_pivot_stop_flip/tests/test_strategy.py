from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.atr_filter_pivot_stop_flip import (
    AtrFilterPivotStopFlip,
    AtrFilterPivotStopFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = AtrFilterPivotStopFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.3,
        )
        strategy = AtrFilterPivotStopFlip(config)
        self.assertEqual(strategy.config.left_bars, 4)

    def test_advance_numeric_path(self) -> None:
        config = AtrFilterPivotStopFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            left_bars=2,
            right_bars=1,
            atr_length=3,
            initial_capital=100000, order_fraction=0.3,
        )
        strategy = AtrFilterPivotStopFlip(config)
        bar_type = config.bar_type
        close = 100.0
        for index in range(25):
            close += 0.1 if index % 5 else -0.2
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.1:.2f}"),
                high=Price.from_str(f"{close + 0.5:.2f}"),
                low=Price.from_str(f"{close - 0.5:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = strategy._advance(bar, trade=False)
            if index > 10:
                self.assertIsNotNone(result)

    def test_stop_touch_before_cancel(self) -> None:
        config = AtrFilterPivotStopFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            left_bars=2,
            right_bars=1,
            atr_length=3,
            initial_capital=100000, order_fraction=0.3,
        )
        strategy = AtrFilterPivotStopFlip(config)
        strategy._price_increment = 0.1
        close = 100.0
        for index in range(12):
            close += 0.05
            strategy._advance(
                Bar(
                    bar_type=config.bar_type,
                    open=Price.from_str(f"{close - 0.1:.2f}"),
                    high=Price.from_str(f"{close + 0.2:.2f}"),
                    low=Price.from_str(f"{close - 0.2:.2f}"),
                    close=Price.from_str(f"{close:.2f}"),
                    volume=Quantity.from_str("1"),
                    ts_event=index + 1,
                    ts_init=index + 1,
                ),
                trade=False,
            )

        strategy._hprice = 100.0
        strategy._long_enabled = True

        breakout_bar = Bar(
            bar_type=config.bar_type,
            open=Price.from_str("100.00"),
            high=Price.from_str("100.10"),
            low=Price.from_str("99.80"),
            close=Price.from_str("100.05"),
            volume=Quantity.from_str("1"),
            ts_event=13,
            ts_init=13,
        )
        self.assertEqual(strategy._advance(breakout_bar, trade=True), (True, False))
        self.assertFalse(strategy._long_enabled)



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
