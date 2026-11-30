from __future__ import annotations

import unittest

from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.atr_average_breakout import __all__
from strategies.atr_average_breakout.strategy import BreakoutSignals
from strategies.atr_average_breakout.strategy import SimpleMovingAverage
from strategies.atr_average_breakout.strategy import WilderAtr
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from strategies.atr_average_breakout.strategy import atr_risk_size_multiplier
from strategies.atr_average_breakout.strategy import evaluate_signals
from strategies.atr_average_breakout.strategy import next_position_side
from strategies.atr_average_breakout.strategy import risk_position_size


class IndicatorTest(unittest.TestCase):
    def test_atr_uses_simple_seed_then_wilder_updates(self) -> None:
        indicator = WilderAtr(period=3)
        indicator.update(11.0, 9.0, 10.0)
        indicator.update(13.0, 10.0, 12.0)
        self.assertIsNone(indicator.value)
        indicator.update(14.0, 11.0, 13.0)
        self.assertAlmostEqual(indicator.value or 0.0, 8.0 / 3.0)
        indicator.update(15.0, 13.0, 14.0)
        self.assertAlmostEqual(indicator.value or 0.0, 22.0 / 9.0)

    def test_sma_exposes_only_a_full_rolling_window(self) -> None:
        indicator = SimpleMovingAverage(period=3)
        indicator.update(1.0)
        indicator.update(2.0)
        self.assertIsNone(indicator.value)
        indicator.update(3.0)
        self.assertEqual(indicator.value, 2.0)
        indicator.update(6.0)
        self.assertEqual(indicator.value, 11.0 / 3.0)


class SignalTest(unittest.TestCase):
    def test_strict_breakouts_and_atr_exits_match_source_bands(self) -> None:
        signals = evaluate_signals(
            high=121.0,
            low=79.0,
            average=100.0,
            atr=10.0,
            multiplier=2.0,
            stop_loss_percentage=1.0,
            take_profit_percentage=2.0,
        )
        self.assertEqual(signals, BreakoutSignals(True, True, True, True))

        boundary = evaluate_signals(
            high=120.0,
            low=80.0,
            average=100.0,
            atr=10.0,
            multiplier=2.0,
            stop_loss_percentage=2.0,
            take_profit_percentage=2.0,
        )
        self.assertEqual(boundary, BreakoutSignals(False, False, False, False))

    def test_last_entry_statement_wins_when_flat_and_both_bands_break(self) -> None:
        both = BreakoutSignals(True, True, True, True)
        self.assertEqual(next_position_side(0, both), -1)

    def test_opposite_breakout_reverses_before_same_side_exit(self) -> None:
        signals = BreakoutSignals(False, True, True, False)
        self.assertEqual(next_position_side(1, signals), -1)
        self.assertEqual(next_position_side(1, BreakoutSignals(True, False, True, False)), 0)

    def test_position_size_uses_equity_risk_divided_by_atr(self) -> None:
        self.assertEqual(risk_position_size(100_000.0, 1.0, 250.0), 4.0)
        self.assertEqual(risk_position_size(100_000.0, 1.0, 0.0), 0.0)
        self.assertEqual(atr_risk_size_multiplier(1.0, 250.0, 250.0), 0.01)
        self.assertEqual(atr_risk_size_multiplier(1.0, 100.0, 0.0), 0.0)


class PackageTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(__all__, ["AtrAverageBreakoutConfig", "AtrAverageBreakoutStrategy"])

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "atr_average_breakout",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(resolved.strategy_cls.__name__, "AtrAverageBreakoutStrategy")
        self.assertEqual(resolved.config_cls.__name__, "AtrAverageBreakoutConfig")

    def test_existing_position_or_reserved_order_blocks_another_entry(self) -> None:
        kwargs = dict(
            initial_capital=100000.0,
            leverage=10.0,
            order_fraction=0.1,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=10.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100000.0,
        )
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(current_gross_exposure=1_000_001.0, reserved_open_order_exposure=0.0, **kwargs)
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(current_gross_exposure=0.0, reserved_open_order_exposure=1_000_001.0, **kwargs)

    def test_leverage_scales_target_notional(self) -> None:
        base = capital_fraction_decision(
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.1,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=10.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100000.0,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
        )
        leveraged = capital_fraction_decision(
            initial_capital=100000.0,
            leverage=2.0,
            order_fraction=0.1,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=10.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100000.0,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
        )
        self.assertEqual(base.target_notional, 10000.0)
        self.assertEqual(leveraged.target_notional, 20000.0)


if __name__ == "__main__":
    unittest.main()
