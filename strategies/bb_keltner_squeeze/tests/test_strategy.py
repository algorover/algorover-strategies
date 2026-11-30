from __future__ import annotations

import ast
import json
from pathlib import Path
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.bb_keltner_squeeze import BbKeltnerSqueeze
from strategies.bb_keltner_squeeze import BbKeltnerSqueezeConfig
from strategies.bb_keltner_squeeze import __all__
from strategies.bb_keltner_squeeze.strategy import PineEma
from strategies.bb_keltner_squeeze.strategy import midc_state
from strategies.bb_keltner_squeeze.strategy import population_mean_std
from strategies.bb_keltner_squeeze.strategy import transition_action
from strategies.bb_keltner_squeeze.strategy import true_range


class IndicatorTests(unittest.TestCase):
    def test_pine_ema_seeds_from_first_value(self) -> None:
        ema = PineEma(3)
        self.assertEqual(ema.update(1.0), 1.0)
        self.assertEqual(ema.update(3.0), 2.0)
        self.assertEqual(ema.update(6.0), 4.0)

    def test_population_standard_deviation(self) -> None:
        mean, deviation = population_mean_std([10.0, 12.0])
        self.assertEqual(mean, 11.0)
        self.assertEqual(deviation, 1.0)

    def test_true_range_includes_close_gap(self) -> None:
        self.assertEqual(true_range(12.0, 10.0, None), 2.0)
        self.assertEqual(true_range(21.0, 19.0, 12.0), 9.0)

    def test_midc_uses_source_upper_band_squeeze_rule(self) -> None:
        self.assertEqual(
            midc_state(
                close=12.0,
                basis=11.0,
                deviation=1.0,
                bb_mult=2.0,
                keltner_ema=11.0,
                range_ema=2.0,
                keltner_mult=1.5,
            ),
            0,
        )
        self.assertEqual(
            midc_state(
                close=12.0,
                basis=11.0,
                deviation=1.0,
                bb_mult=2.0,
                keltner_ema=11.0,
                range_ema=1.0,
                keltner_mult=1.5,
            ),
            1,
        )


class LifecycleTests(unittest.TestCase):
    def test_squeeze_exit_opens_in_basis_direction(self) -> None:
        self.assertEqual(transition_action(0, 1), "LONG")
        self.assertEqual(transition_action(0, 2), "SHORT")
        self.assertIsNone(transition_action(0, 0))

    def test_non_squeeze_state_change_closes(self) -> None:
        self.assertEqual(transition_action(1, 0), "CLOSE")
        self.assertEqual(transition_action(1, 2), "CLOSE")
        self.assertEqual(transition_action(2, 1), "CLOSE")
        self.assertIsNone(transition_action(2, 2))


class PackageTests(unittest.TestCase):
    def test_config_preserves_source_defaults(self) -> None:
        config = BbKeltnerSqueezeConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"
            ),
                    initial_capital=100000.0, leverage=1.0, order_fraction=0.3, max_total_exposure_fraction=1.0, max_equivalent_leverage=1.0,)
        self.assertEqual(config.length, 20)
        self.assertEqual(config.bb_mult, 2.0)
        self.assertTrue(config.use_true_range)
        self.assertEqual(config.keltner_mult, 1.5)
        self.assertEqual(config.order_fraction, 0.3)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(__all__, ["BbKeltnerSqueeze", "BbKeltnerSqueezeConfig"])
        self.assertTrue(issubclass(BbKeltnerSqueezeConfig, object))
        self.assertTrue(issubclass(BbKeltnerSqueeze, object))

    def test_local_discovery(self) -> None:
        try:
            from algorover_backtest_core.discovery import resolve_strategy
        except ModuleNotFoundError:
            self.skipTest("algorover.discovery is not installed in this checkout")
        resolved = resolve_strategy("bb_keltner_squeeze", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(resolved.strategy_cls, BbKeltnerSqueeze)
        self.assertIs(resolved.config_cls, BbKeltnerSqueezeConfig)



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
