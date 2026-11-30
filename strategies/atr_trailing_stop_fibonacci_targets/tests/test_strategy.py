import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from strategies.atr_trailing_stop_fibonacci_targets import AtrTrailingStopFibonacciTargets
from strategies.atr_trailing_stop_fibonacci_targets import AtrTrailingStopFibonacciTargetsConfig
from strategies.atr_trailing_stop_fibonacci_targets.strategy import _AtrFibSignal


class AtrTrailingStopFibonacciTargetsTests(unittest.TestCase):
    def test_fmz_execution_defaults_are_preserved(self):
        config = AtrTrailingStopFibonacciTargetsConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
        )

        self.assertEqual(config.atr_period, 5)
        self.assertEqual(config.atr_factor, 3.5)
        self.assertEqual(config.fib1_level, 61.8)
        self.assertEqual(config.fib2_level, 78.6)
        self.assertEqual(config.fib3_level, 88.6)

    def test_signal_preserves_source_long_and_short_conditions(self):
        long_signal = _AtrFibSignal(1.0, 61.8, 78.6, 88.6)
        short_signal = _AtrFibSignal(1.0, 61.8, 78.6, 88.6)

        long_results = [
            long_signal.update(close, close, close, atr=1.0)
            for close in (10.0, 11.0, 12.0)
        ]
        short_results = [
            short_signal.update(close, close, close, atr=1.0)
            for close in (12.0, 11.0, 10.0)
        ]

        self.assertTrue(long_results[-1].long_entry)
        self.assertFalse(long_results[-1].short_entry)
        self.assertTrue(short_results[-1].short_entry)
        self.assertFalse(short_results[-1].long_entry)

    def test_fibonacci_values_exist_only_when_trend_changes(self):
        signal = _AtrFibSignal(1.0, 50.0, 75.0, 100.0)

        first_trend = signal.update(12.0, 12.0, 12.0, atr=1.0)
        signal.update(13.0, 13.0, 13.0, atr=1.0)
        continuing = signal.update(14.0, 14.0, 14.0, atr=1.0)
        changed = signal.update(12.0, 10.0, 10.0, atr=1.0)

        self.assertIsNone(first_trend.fib_levels)
        self.assertIsNone(continuing.fib_levels)
        self.assertEqual(changed.trend, -1)
        self.assertEqual(changed.trail_stop, 11.0)
        self.assertEqual(changed.fib_levels, (10.5, 10.75, 11.0))

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = AtrTrailingStopFibonacciTargetsConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            atr_period=strategy_data["atr_period"],
            atr_factor=strategy_data["atr_factor"],
            fib1_level=strategy_data["fib1_level"],
            fib2_level=strategy_data["fib2_level"],
            fib3_level=strategy_data["fib3_level"],
            initial_capital=strategy_data["initial_capital"],
            order_fraction=strategy_data["order_fraction"],
            warmup_days=strategy_data["warmup_days"],
        )

        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertFalse(payload["backtest"]["download"])

    def test_local_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "atr_trailing_stop_fibonacci_targets",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.config_cls, AtrTrailingStopFibonacciTargetsConfig)
        self.assertIs(descriptor.strategy_cls, AtrTrailingStopFibonacciTargets)


class ExposureRejectTests(unittest.TestCase):
    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000.0,
                current_gross_exposure=70001.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000.0,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=70001.0,
            )


if __name__ == "__main__":
    unittest.main()
