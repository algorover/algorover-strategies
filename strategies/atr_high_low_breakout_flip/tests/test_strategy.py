from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.atr_high_low_breakout_flip import (
    AtrHighLowBreakoutFlip,
    AtrHighLowBreakoutFlipConfig,
)


def _bar(high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.1f}"),
        high=Price.from_str(f"{high:.1f}"),
        low=Price.from_str(f"{low:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("15"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_defaults(self) -> None:
        config = AtrHighLowBreakoutFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.3,
        )
        self.assertEqual(config.atr_length, 20)

    def test_advance_warms_atr_path(self) -> None:
        strategy = AtrHighLowBreakoutFlip(
            AtrHighLowBreakoutFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                atr_length=3,
                initial_capital=100000, order_fraction=0.3,
            )
        )
        signals = None
        close = 100.0
        for i in range(10):
            close += 0.5
            signals = strategy._advance(_bar(close + 2, close - 2, close, i + 1), trade=True)
        if signals is not None:
            self.assertIn("long", signals)
            self.assertIn("short", signals)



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
