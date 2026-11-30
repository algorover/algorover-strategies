from __future__ import annotations
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.atr_trailing_stops_strategy import __all__
from strategies.atr_trailing_stops_strategy.strategy import AtrTrailingStopsConfig
from strategies.atr_trailing_stops_strategy.strategy import CrossSignals
from strategies.atr_trailing_stops_strategy.strategy import WilderAtr
from strategies.atr_trailing_stops_strategy.strategy import calculate_trailing_stop
from strategies.atr_trailing_stops_strategy.strategy import evaluate_crosses
from strategies.atr_trailing_stops_strategy.strategy import next_position_side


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

    def test_trailing_stop_preserves_each_pine_branch(self) -> None:
        self.assertEqual(calculate_trailing_stop(None, 100.0, 110.0, 2.0, 3.5), 103.0)
        self.assertEqual(calculate_trailing_stop(100.0, 105.0, 108.0, 2.0, 3.5), 101.0)
        self.assertEqual(calculate_trailing_stop(100.0, 95.0, 92.0, 2.0, 3.5), 99.0)
        self.assertEqual(calculate_trailing_stop(100.0, 95.0, 105.0, 2.0, 3.5), 98.0)
        self.assertEqual(calculate_trailing_stop(100.0, 105.0, 95.0, 2.0, 3.5), 102.0)


class SignalTest(unittest.TestCase):
    def test_crosses_use_strict_current_and_inclusive_previous_comparisons(self) -> None:
        self.assertEqual(evaluate_crosses(100.0, 100.0, 102.0, 101.0), CrossSignals(True, False))
        self.assertEqual(evaluate_crosses(100.0, 100.0, 98.0, 99.0), CrossSignals(False, True))
        self.assertEqual(evaluate_crosses(100.0, None, 102.0, 101.0), CrossSignals(False, False))
        self.assertEqual(evaluate_crosses(100.0, 100.0, 100.0, 100.0), CrossSignals(False, False))

    def test_long_only_sell_closes_while_short_mode_reverses(self) -> None:
        sell = CrossSignals(buy=False, sell=True)
        buy = CrossSignals(buy=True, sell=False)
        self.assertEqual(next_position_side(1, sell, use_shorts=False), 0)
        self.assertEqual(next_position_side(1, sell, use_shorts=True), -1)
        self.assertEqual(next_position_side(-1, buy, use_shorts=True), 1)
        self.assertEqual(next_position_side(1, CrossSignals(False, False), False), 1)


class PackageTest(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = AtrTrailingStopsConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            atr_period=5,
            atr_multiplier=3.5,
            use_shorts=False,
            warmup_days=1,
            trade_start_ns=1,
            initial_capital=100000,
            leverage=10.0,
            order_fraction=0.1,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        self.assertEqual(config.atr_period, 5)
        self.assertEqual(config.atr_multiplier, 3.5)
        self.assertFalse(config.use_shorts)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = AtrTrailingStopsConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            atr_period=strategy["atr_period"],
            atr_multiplier=strategy["atr_multiplier"],
            use_shorts=strategy["use_shorts"],
            warmup_days=strategy["warmup_days"],
            trade_start_ns=strategy["trade_start_ns"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(__all__, ["AtrTrailingStopsConfig", "AtrTrailingStopsStrategy"])

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "atr_trailing_stops_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(resolved.strategy_cls.__name__, "AtrTrailingStopsStrategy")
        self.assertEqual(resolved.config_cls.__name__, "AtrTrailingStopsConfig")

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
