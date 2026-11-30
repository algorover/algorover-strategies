from __future__ import annotations

import ast

import json
from pathlib import Path
import unittest

import numpy as np
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.optimal_pairs_trading.model import fit_ou_mle
from strategies.optimal_pairs_trading.model import select_allocation
from strategies.optimal_pairs_trading.strategy import OptimalPairsTradingConfig


class OptimalPairsTradingTests(unittest.TestCase):
    def test_ou_mle_recovers_discrete_process(self) -> None:
        values = [0.5]
        for _ in range(80):
            values.append(0.04 + 0.8 * values[-1])
        mean, drift, volatility, likelihood = fit_ou_mle(np.asarray(values), dt=0.01)
        self.assertAlmostEqual(mean, 0.2, delta=1e-6)
        self.assertGreater(drift, 0.0)
        self.assertGreater(volatility, 0.0)
        self.assertTrue(np.isfinite(likelihood))

    def test_allocation_search_uses_source_grid(self) -> None:
        base = np.linspace(100.0, 130.0, 80)
        oscillation = np.sin(np.arange(80) / 3.0)
        prices_b = base
        prices_a = 100.0 * (0.6 * prices_b / prices_b[0] + 0.4 + oscillation / 100.0)
        _, _, _, allocation = select_allocation(prices_a, prices_b, dt=1.0 / 120.0)
        self.assertAlmostEqual(allocation, 0.6, delta=0.08)

    def test_default_preset_preserves_pair_and_quarterly_model_inputs(self) -> None:
        path = Path(__file__).resolve().parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        self.assertEqual([item.split(":", 1)[0] for item in strategy["instrument_ids"]], ["GLD", "SLV"])
        self.assertEqual((strategy["lookback"], strategy["allocation_steps"]), (252, 100))
        self.assertEqual(preset["backtest"]["venues"]["ALPACA"]["account_type"], "MARGIN")
        OptimalPairsTradingConfig(
            instrument_ids=tuple(InstrumentId.from_str(item) for item in strategy["instrument_ids"]),
            bar_types=tuple(BarType.from_str(item) for item in strategy["bar_types"]),
            lookback=strategy["lookback"],
            allocation_steps=strategy["allocation_steps"],
                        warmup_days=strategy["warmup_days"],
            evaluation_start_ns=1,
        )


    def test_v3_stop_exposure_arguments_and_sizing_cap(self) -> None:
        import importlib
        from types import SimpleNamespace
        from unittest.mock import patch

        module = importlib.import_module("strategies.optimal_pairs_trading.strategy")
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
