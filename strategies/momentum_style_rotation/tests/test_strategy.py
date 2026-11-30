from __future__ import annotations

import ast

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.momentum_style_rotation.strategy import MomentumStyleRotationConfig
from strategies.momentum_style_rotation.strategy import is_month_start_candidate
from strategies.momentum_style_rotation.strategy import rank_style_momentum
from strategies.momentum_style_rotation.strategy import source_long_short_targets


class MomentumStyleRotationTests(unittest.TestCase):
    def test_ranking_uses_240_session_absolute_momentum(self) -> None:
        closes = [[100.0] * 240 + [100.0 + score] for score in (3, 5, -1, 8, 2, 4)]
        self.assertEqual(rank_style_momentum(closes, 240), (2, 4, 0, 5, 1, 3))

    def test_targets_preserve_executable_source_direction(self) -> None:
        self.assertEqual(source_long_short_targets((2, 4, 0, 5, 1, 3)), (2, 3))

    def test_month_start_does_not_backfill_a_midmonth_evaluation_start(self) -> None:
        self.assertTrue(is_month_start_candidate(1))
        self.assertTrue(is_month_start_candidate(7))
        self.assertFalse(is_month_start_candidate(28))

    def test_default_preset_preserves_six_style_etfs_and_margin_contract(self) -> None:
        path = Path(__file__).resolve().parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        self.assertEqual([item.split(":", 1)[0] for item in strategy["instrument_ids"]], [
            "IJJ", "IJK", "IJS", "IJT", "IVE", "IVW",
        ])
        self.assertEqual(strategy["momentum_period"], 240)
        self.assertEqual(strategy["order_fraction"], 0.5)
        self.assertTrue(all("-1-DAY-" in item for item in strategy["bar_types"]))
        self.assertIn("-1-MINUTE-", strategy["trigger_bar_type"])
        self.assertEqual(preset["backtest"]["venues"]["ALPACA"]["account_type"], "MARGIN")
        MomentumStyleRotationConfig(
            instrument_ids=tuple(InstrumentId.from_str(item) for item in strategy["instrument_ids"]),
            bar_types=tuple(BarType.from_str(item) for item in strategy["bar_types"]),
            trigger_bar_type=BarType.from_str(strategy["trigger_bar_type"]),
            momentum_period=strategy["momentum_period"],
            order_fraction=strategy["order_fraction"],
            warmup_days=strategy["warmup_days"],
            evaluation_start_ns=1,
        )


    def test_v3_stop_exposure_arguments_and_sizing_cap(self) -> None:
        import importlib
        from types import SimpleNamespace
        from unittest.mock import patch

        module = importlib.import_module("strategies.momentum_style_rotation.strategy")
        self.assertTrue(module.protective_stop_hit(side="LONG", entry=100.0, price=95.0, stop_loss_pct=0.05))
        self.assertFalse(module.protective_stop_hit(side="LONG", entry=100.0, price=96.0, stop_loss_pct=0.05))
        self.assertTrue(module.protective_stop_hit(side="SHORT", entry=100.0, price=105.0, stop_loss_pct=0.05))
        tree = ast.parse((Path(__file__).resolve().parents[1] / "strategy.py").read_text(encoding="utf-8"))
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "capital_fraction_decision"
        ]
        self.assertTrue(calls)
        for call in calls:
            names = {keyword.arg for keyword in call.keywords}
            self.assertTrue({"current_equity", "current_gross_exposure", "reserved_open_order_exposure"} <= names)
        preset = json.loads((Path(__file__).resolve().parents[1] / "configs" / "default.json").read_text(encoding="utf-8"))
        for key in (
            "initial_capital", "leverage", "order_fraction", "max_equivalent_leverage",
            "max_total_exposure_fraction", "stop_loss_pct",
        ):
            self.assertIn(key, preset["strategy"])
        self.assertNotIn("notional_fraction", preset["strategy"])
        self.assertNotIn("leg_fraction", preset["strategy"])
        strategy_cls = next(
            cls for cls in vars(module).values()
            if isinstance(cls, type) and hasattr(cls, "_sized_quantity")
        )
        strategy = SimpleNamespace(
            config=SimpleNamespace(
                initial_capital=100000.0,
                leverage=1.0,
                order_fraction=1.0,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                instrument_id="SPY:ARCA.ALPACA",
                instrument_ids=("SPY:ARCA.ALPACA",),
            ),
            portfolio=object(),
            cache=object(),
        )
        strategy._exposure_ids = strategy_cls._exposure_ids.__get__(strategy, strategy_cls)
        instrument = SimpleNamespace(
            id="SPY:ARCA.ALPACA",
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: raw,
        )
        blocked = SimpleNamespace(current_equity=100000.0, current_gross_exposure=100000.0, reserved_open_order_exposure=0.0)
        with patch.object(module, "account_exposure_snapshot", return_value=blocked):
            self.assertIsNone(strategy_cls._sized_quantity(strategy, instrument, 100.0))
        reserved = SimpleNamespace(current_equity=100000.0, current_gross_exposure=0.0, reserved_open_order_exposure=100000.0)
        with patch.object(module, "account_exposure_snapshot", return_value=reserved):
            self.assertIsNone(strategy_cls._sized_quantity(strategy, instrument, 100.0))
        open_book = SimpleNamespace(current_equity=100000.0, current_gross_exposure=0.0, reserved_open_order_exposure=0.0)
        with patch.object(module, "account_exposure_snapshot", return_value=open_book):
            quantity = strategy_cls._sized_quantity(strategy, instrument, 100.0)
        self.assertAlmostEqual(float(quantity), 1000.0)


if __name__ == "__main__":
    unittest.main()
