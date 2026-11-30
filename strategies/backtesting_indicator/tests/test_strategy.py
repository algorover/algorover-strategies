from __future__ import annotations
import json
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.backtesting_indicator.strategy import BacktestingIndicator
from strategies.backtesting_indicator.strategy import BacktestingIndicatorConfig
from strategies.backtesting_indicator.strategy import BacktestingIndicatorState


def update_state(
    state: BacktestingIndicatorState,
    *,
    close: float,
    previous_close: float,
    fast_ema: float = 11.0,
    previous_fast_ema: float = 9.0,
    slow_ema: float = 10.0,
    previous_slow_ema: float = 10.0,
    trend_ema: float = 8.0,
) -> str | None:
    """Apply one bar with the exact FMZ numeric defaults used by the rule tests."""
    return state.update(
        close=close,
        previous_close=previous_close,
        fast_ema=fast_ema,
        previous_fast_ema=previous_fast_ema,
        slow_ema=slow_ema,
        previous_slow_ema=previous_slow_ema,
        trend_ema=trend_ema,
        stop_loss_pct=0.035,
        trail_arm_pct=0.0065,
        trail_stop_pct=0.003,
    )


class BacktestingIndicatorRulesTest(unittest.TestCase):
    def test_buy_requires_fast_crossover_and_close_above_trend_ema(self) -> None:
        state = BacktestingIndicatorState()
        self.assertEqual(update_state(state, close=100.0, previous_close=99.0), "LONG")

        rejected = BacktestingIndicatorState()
        self.assertIsNone(
            update_state(
                rejected,
                close=100.0,
                previous_close=99.0,
                trend_ema=101.0,
            )
        )

    def test_redundant_buy_is_suppressed_until_a_sell(self) -> None:
        state = BacktestingIndicatorState()
        self.assertEqual(update_state(state, close=100.0, previous_close=99.0), "LONG")
        self.assertIsNone(update_state(state, close=101.0, previous_close=100.0))

    def test_fixed_stop_cross_reverses_short(self) -> None:
        state = BacktestingIndicatorState()
        self.assertEqual(update_state(state, close=100.0, previous_close=99.0), "LONG")
        self.assertEqual(
            update_state(
                state,
                close=96.4,
                previous_close=97.0,
                previous_fast_ema=11.0,
            ),
            "SHORT",
        )

    def test_trailing_stop_must_arm_before_it_can_reverse_short(self) -> None:
        state = BacktestingIndicatorState()
        self.assertEqual(update_state(state, close=100.0, previous_close=99.0), "LONG")
        self.assertIsNone(
            update_state(
                state,
                close=100.5,
                previous_close=100.0,
                previous_fast_ema=11.0,
            )
        )
        self.assertFalse(state.trail_active)
        self.assertIsNone(
            update_state(
                state,
                close=101.0,
                previous_close=100.5,
                previous_fast_ema=11.0,
            )
        )
        self.assertTrue(state.trail_active)
        self.assertEqual(
            update_state(
                state,
                close=100.6,
                previous_close=101.0,
                previous_fast_ema=11.0,
            ),
            "SHORT",
        )

    def test_discovery_resolves_exact_concrete_classes(self) -> None:
        resolved = resolve_strategy(
            "backtesting_indicator",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, BacktestingIndicator)
        self.assertIs(resolved.config_cls, BacktestingIndicatorConfig)

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))["strategy"]


def _sizing_kwargs() -> dict[str, float]:
    return {
        "initial_capital": float(DEFAULTS["initial_capital"]),
        "leverage": float(DEFAULTS["leverage"]),
        "order_fraction": float(DEFAULTS["order_fraction"]),
        "max_total_exposure_fraction": float(DEFAULTS["max_total_exposure_fraction"]),
        "max_equivalent_leverage": float(DEFAULTS["max_equivalent_leverage"]),
    }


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
                price=100.0,
                contract_multiplier=1.0,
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
                price=100.0,
                contract_multiplier=1.0,
                current_equity=equity,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=exposure_cap - order_notional + 1.0,
            )


if __name__ == "__main__":
    unittest.main()
