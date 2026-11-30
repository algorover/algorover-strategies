from __future__ import annotations

import ast

import importlib
import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.january_barometer.strategy import JanuaryBarometer
from strategies.january_barometer.strategy import JanuaryBarometerConfig
from strategies.january_barometer.strategy import january_target


class JanuaryBarometerTests(unittest.TestCase):
    def test_target_changes_only_at_january_and_february_boundaries(self) -> None:
        self.assertIsNone(january_target(8, None, None))
        self.assertIsNone(january_target(8, 8, None))
        self.assertEqual(january_target(1, 12, None), "EQUITY")
        self.assertEqual(january_target(2, 1, 0.01), "EQUITY")
        self.assertEqual(january_target(2, 1, 0.0), "DEFENSIVE")
        self.assertEqual(january_target(2, 1, -0.01), "DEFENSIVE")

    def test_default_config_preserves_spy_bil_and_iex_feed(self) -> None:
        path = Path(__file__).resolve().parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        values = preset["strategy"]
        markets = preset["backtest"]["markets"]
        venue = preset["backtest"]["venues"]["ALPACA"]

        self.assertEqual(values["equity_instrument_id"], "SPY:ARCA.ALPACA")
        self.assertEqual(values["defensive_instrument_id"], "BIL:ARCA.ALPACA")
        self.assertEqual({item["instrument_id"] for item in markets}, {
            values["equity_instrument_id"], values["defensive_instrument_id"],
        })
        self.assertEqual(venue["feed"], "iex")
        self.assertEqual(venue["adjustment"], "all")

        JanuaryBarometerConfig(
            equity_instrument_id=InstrumentId.from_str(values["equity_instrument_id"]),
            equity_bar_type=BarType.from_str(values["equity_bar_type"]),
            defensive_instrument_id=InstrumentId.from_str(values["defensive_instrument_id"]),
            defensive_bar_type=BarType.from_str(values["defensive_bar_type"]),
                        warmup_days=values["warmup_days"],
            evaluation_start_ns=1,
        )

    def test_package_exports_exactly_one_config_and_strategy_subclass(self) -> None:
        package = importlib.import_module("strategies.january_barometer")
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(configs, [JanuaryBarometerConfig])
        self.assertEqual(strategies, [JanuaryBarometer])


    def test_v3_stop_exposure_arguments_and_sizing_cap(self) -> None:
        import importlib
        from types import SimpleNamespace
        from unittest.mock import patch

        module = importlib.import_module("strategies.january_barometer.strategy")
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
