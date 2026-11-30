from __future__ import annotations

import ast
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.bb_breakout_strategy import BbBreakoutStrategy
from strategies.bb_breakout_strategy import BbBreakoutStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class BbBreakoutStrategyTest(unittest.TestCase):
    def test_default_config_preserves_fmz_numeric_defaults(self) -> None:
        config = BbBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"), initial_capital=100000.0, leverage=1.0, order_fraction=0.3, max_total_exposure_fraction=1.0, max_equivalent_leverage=1.0,
        )

        self.assertEqual(config.length, 20)
        self.assertEqual(config.multiplier, 2.0)
        self.assertEqual(config.offset, 0)
        self.assertEqual(config.trade_size, 1.0)

    def test_breakout_signals_require_a_true_cross(self) -> None:
        signals = BbBreakoutStrategy._breakout_signals(100.0, 100.0, 90.0, 111.0, 110.0, 91.0)
        self.assertEqual(signals, (True, False))

        signals = BbBreakoutStrategy._breakout_signals(111.0, 110.0, 90.0, 112.0, 111.0, 91.0)
        self.assertEqual(signals, (False, False))

        signals = BbBreakoutStrategy._breakout_signals(90.0, 110.0, 90.0, 88.0, 109.0, 89.0)
        self.assertEqual(signals, (False, True))

    def test_first_ready_bar_cannot_emit_a_cross(self) -> None:
        signals = BbBreakoutStrategy._breakout_signals(None, None, None, 111.0, 110.0, 90.0)
        self.assertEqual(signals, (False, False))

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.bb_breakout_strategy as package

        concrete_configs = [
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, BbBreakoutStrategyConfig)
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, BbBreakoutStrategy)
        ]

        self.assertEqual(concrete_configs, [BbBreakoutStrategyConfig])
        self.assertEqual(concrete_strategies, [BbBreakoutStrategy])
        self.assertEqual(package.__all__, ["BbBreakoutStrategy", "BbBreakoutStrategyConfig"])

    def test_default_config_is_a_consistent_recommended_preset(self) -> None:
        defaults = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())

        self.assertEqual(
            defaults["strategy"]["instrument_id"],
            defaults["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            defaults["strategy"]["bar_type"],
            defaults["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(defaults["backtest"]["days"], 90)
        self.assertEqual(defaults["strategy"]["order_fraction"], 0.95)
        self.assertNotIn("trade_size", defaults["strategy"])



    def test_existing_position_or_reserved_order_rejects_second_opening(self) -> None:
        preset = json.loads(
            (Path(__file__).resolve().parents[1] / "configs" / "default.json").read_text(encoding="utf-8")
        )
        params = preset["strategy"]
        decision_kwargs = {
            "initial_capital": float(params["initial_capital"]),
            "leverage": float(params["leverage"]),
            "order_fraction": float(params["order_fraction"]),
            "max_total_exposure_fraction": float(params["max_total_exposure_fraction"]),
            "max_equivalent_leverage": float(params["max_equivalent_leverage"]),
            "price": 100.0,
            "contract_multiplier": 1.0,
            "current_equity": float(params["initial_capital"]),
        }
        flat = capital_fraction_decision(
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
            **decision_kwargs,
        )
        blocked = flat.maximum_notional - flat.target_notional + 1.0
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                current_gross_exposure=blocked,
                reserved_open_order_exposure=0.0,
                **decision_kwargs,
            )
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                current_gross_exposure=0.0,
                reserved_open_order_exposure=blocked,
                **decision_kwargs,
            )

    def test_capital_fraction_decision_requires_explicit_exposure_args(self) -> None:
        source = Path(__file__).resolve().parents[1] / "strategy.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("capital_fraction_decision")
        ]
        self.assertTrue(calls)
        required = {"current_equity", "current_gross_exposure", "reserved_open_order_exposure"}
        for call in calls:
            self.assertTrue(required.issubset({keyword.arg for keyword in call.keywords}))

if __name__ == "__main__":
    unittest.main()
