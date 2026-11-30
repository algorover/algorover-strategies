from __future__ import annotations
import json
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.atr_trailing_stop_strategy.strategy import AtrTrailingStopConfig
from strategies.atr_trailing_stop_strategy import __all__
from strategies.atr_trailing_stop_strategy.strategy import ChannelState
from strategies.atr_trailing_stop_strategy.strategy import CrossSignals
from strategies.atr_trailing_stop_strategy.strategy import PineEma
from strategies.atr_trailing_stop_strategy.strategy import WilderAtr
from strategies.atr_trailing_stop_strategy.strategy import evaluate_crosses
from strategies.atr_trailing_stop_strategy.strategy import next_position_side


class IndicatorTest(unittest.TestCase):
    def test_ema_starts_from_first_close_and_uses_pine_alpha(self) -> None:
        indicator = PineEma(period=3)
        indicator.update(10.0)
        self.assertEqual(indicator.value, 10.0)
        indicator.update(14.0)
        self.assertEqual(indicator.value, 12.0)
        indicator.update(18.0)
        self.assertEqual(indicator.value, 15.0)

    def test_atr_uses_simple_seed_then_wilder_updates(self) -> None:
        indicator = WilderAtr(period=3)
        indicator.update(11.0, 9.0, 10.0)
        indicator.update(13.0, 10.0, 12.0)
        self.assertIsNone(indicator.value)
        indicator.update(14.0, 11.0, 13.0)
        self.assertAlmostEqual(indicator.value or 0.0, 8.0 / 3.0)
        indicator.update(15.0, 13.0, 14.0)
        self.assertAlmostEqual(indicator.value or 0.0, 22.0 / 9.0)


class SignalTest(unittest.TestCase):
    def test_lower_crossunder_enters_long_in_source_direction(self) -> None:
        previous = ChannelState(price=90.0, upper=110.0, lower=90.0)
        current = ChannelState(price=88.0, upper=108.0, lower=89.0)
        self.assertEqual(evaluate_crosses(previous, current), CrossSignals(True, False))

    def test_upper_cross_enters_short_in_source_direction(self) -> None:
        previous = ChannelState(price=110.0, upper=110.0, lower=90.0)
        current = ChannelState(price=112.0, upper=111.0, lower=91.0)
        self.assertEqual(evaluate_crosses(previous, current), CrossSignals(False, True))

    def test_crosses_are_strict_and_require_previous_state(self) -> None:
        current = ChannelState(price=90.0, upper=110.0, lower=90.0)
        self.assertEqual(evaluate_crosses(None, current), CrossSignals(False, False))
        self.assertEqual(evaluate_crosses(current, current), CrossSignals(False, False))

    def test_opposite_signal_reverses_and_no_signal_holds(self) -> None:
        self.assertEqual(next_position_side(-1, CrossSignals(True, False)), 1)
        self.assertEqual(next_position_side(1, CrossSignals(False, True)), -1)
        self.assertEqual(next_position_side(1, CrossSignals(False, False)), 1)


class PackageTest(unittest.TestCase):
    def test_managed_config_requires_explicit_sizing_fields(self) -> None:
        config = AtrTrailingStopConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("SOLUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000,
            leverage=10.0,
            order_fraction=0.1,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=2.0,
        )
        self.assertEqual(config.order_fraction, 0.1)
        self.assertEqual(config.max_equivalent_leverage, 2.0)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(__all__, ["AtrTrailingStopConfig", "AtrTrailingStopStrategy"])

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "atr_trailing_stop_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(resolved.strategy_cls.__name__, "AtrTrailingStopStrategy")
        self.assertEqual(resolved.config_cls.__name__, "AtrTrailingStopConfig")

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
        exposure_cap = min(
            equity * max_equivalent_leverage,
            equity * leverage * max_total_exposure_fraction,
        )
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
        exposure_cap = min(
            equity * max_equivalent_leverage,
            equity * leverage * max_total_exposure_fraction,
        )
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
