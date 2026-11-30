from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from strategies.baguette_by_multigrain import BaguetteByMultigrainStrategy
from strategies.baguette_by_multigrain import BaguetteByMultigrainStrategyConfig
from strategies.baguette_by_multigrain.strategy import BaguetteSignalCalculator

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())["strategy"]


def _sizing_kwargs() -> dict[str, float]:
    return {
        "initial_capital": float(DEFAULTS["initial_capital"]),
        "leverage": float(DEFAULTS["leverage"]),
        "order_fraction": float(DEFAULTS["order_fraction"]),
        "max_total_exposure_fraction": float(DEFAULTS["max_total_exposure_fraction"]),
        "max_equivalent_leverage": float(DEFAULTS["max_equivalent_leverage"]),
    }


class BaguetteSignalCalculatorTest(unittest.TestCase):
    def test_source_defaults_construct_the_calculator(self) -> None:
        calculator = BaguetteSignalCalculator(
            jma_length=144,
            jma_phase=34,
            atr_length=34,
            atr_multiplier=3.0,
        )

        self.assertEqual(calculator.jma_length, 144)
        self.assertEqual(calculator.jma_phase, 34)
        self.assertEqual(calculator.atr_length, 34)
        self.assertEqual(calculator.atr_multiplier, 3.0)

    def test_wilder_atr_starts_after_the_source_window(self) -> None:
        calculator = BaguetteSignalCalculator(2, 0, 3, 2.0)

        first = calculator.update(11.0, 9.0, 10.0)
        second = calculator.update(12.0, 9.0, 11.0)
        third = calculator.update(13.0, 9.0, 12.0)

        self.assertIsNone(first.upper)
        self.assertIsNone(second.upper)
        self.assertIsNotNone(third.upper)
        assert third.upper is not None
        self.assertAlmostEqual(third.upper - third.jma, 6.0)

    def test_crosses_preserve_the_source_direction(self) -> None:
        calculator = BaguetteSignalCalculator(2, 0, 1, 0.0)

        calculator.update(10.0, 10.0, 10.0)
        long_signal = calculator.update(1.0, 1.0, 1.0)
        short_signal = calculator.update(20.0, 20.0, 20.0)

        self.assertTrue(long_signal.enter_long)
        self.assertFalse(long_signal.enter_short)
        self.assertTrue(short_signal.enter_short)
        self.assertFalse(short_signal.enter_long)

    def test_reset_clears_recursive_state(self) -> None:
        calculator = BaguetteSignalCalculator(2, 0, 3, 1.0)
        calculator.update(11.0, 9.0, 10.0)
        calculator.reset()

        signal = calculator.update(11.0, 9.0, 10.0)

        self.assertEqual(calculator.bar_count, 1)
        self.assertIsNone(signal.upper)


class PackageContractTest(unittest.TestCase):
    def test_exports_one_concrete_config_and_strategy(self) -> None:
        self.assertTrue(issubclass(BaguetteByMultigrainStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(BaguetteByMultigrainStrategy, Strategy))

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        package_root = Path(__file__).resolve().parents[1]
        preset = json.loads((package_root / "configs" / "default.json").read_text())
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]

        InstrumentId.from_str(strategy["instrument_id"])
        BarType.from_str(strategy["bar_type"])
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertEqual(strategy["trade_size"], 0.01)
        self.assertGreater(strategy["warmup_days"], 0)

    def test_local_discovery_resolves_the_package(self) -> None:
        resolved = resolve_strategy(
            "baguette_by_multigrain",
            strategies_root=Path(__file__).parents[2],
        )

        self.assertIs(resolved.strategy_cls, BaguetteByMultigrainStrategy)
        self.assertIs(resolved.config_cls, BaguetteByMultigrainStrategyConfig)


class ExposureRejectTests(unittest.TestCase):
    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        equity = float(DEFAULTS["initial_capital"])
        leverage = float(DEFAULTS["leverage"])
        order_fraction = float(DEFAULTS["order_fraction"])
        max_total_exposure_fraction = float(DEFAULTS["max_total_exposure_fraction"])
        max_equivalent_leverage = float(DEFAULTS["max_equivalent_leverage"])
        exposure_cap = equity * max_equivalent_leverage
        order_notional = equity * order_fraction * leverage
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                **_sizing_kwargs(),
                price=100000.0,
                current_equity=equity,
                current_gross_exposure=exposure_cap - order_notional + 1.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        equity = float(DEFAULTS["initial_capital"])
        leverage = float(DEFAULTS["leverage"])
        order_fraction = float(DEFAULTS["order_fraction"])
        max_total_exposure_fraction = float(DEFAULTS["max_total_exposure_fraction"])
        max_equivalent_leverage = float(DEFAULTS["max_equivalent_leverage"])
        exposure_cap = equity * max_equivalent_leverage
        order_notional = equity * order_fraction * leverage
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                **_sizing_kwargs(),
                price=100000.0,
                current_equity=equity,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=exposure_cap - order_notional + 1.0,
            )


if __name__ == "__main__":
    unittest.main()
