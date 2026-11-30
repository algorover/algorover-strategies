from __future__ import annotations

import ast

from datetime import date
import importlib
import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.preholiday_effect.strategy import PreholidayEffect
from strategies.preholiday_effect.strategy import PreholidayEffectConfig
from strategies.preholiday_effect.strategy import has_public_holiday
from strategies.preholiday_effect.strategy import us_public_holidays


class PreholidayEffectTests(unittest.TestCase):
    def test_public_holiday_rules_cover_observed_and_floating_dates(self) -> None:
        holidays = us_public_holidays(2026)
        self.assertIn(date(2026, 7, 3), holidays)
        self.assertIn(date(2026, 11, 26), holidays)
        self.assertIn(date(2026, 6, 19), holidays)

    def test_signal_uses_two_calendar_day_window(self) -> None:
        self.assertTrue(has_public_holiday(date(2026, 7, 2), 2))
        self.assertTrue(has_public_holiday(date(2026, 7, 3), 2))
        self.assertFalse(has_public_holiday(date(2026, 6, 30), 2))

    def test_default_config_preserves_spy_and_iex_feed(self) -> None:
        path = Path(__file__).resolve().parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        values = preset["strategy"]
        venue = preset["backtest"]["venues"]["ALPACA"]
        self.assertEqual(values["instrument_id"], "SPY:ARCA.ALPACA")
        self.assertEqual(values["lookahead_days"], 2)
        self.assertEqual(venue["feed"], "iex")
        PreholidayEffectConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            lookahead_days=values["lookahead_days"],
                        warmup_days=values["warmup_days"],
            evaluation_start_ns=1,
        )

    def test_package_exports_exactly_one_config_and_strategy_subclass(self) -> None:
        package = importlib.import_module("strategies.preholiday_effect")
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(configs, [PreholidayEffectConfig])
        self.assertEqual(strategies, [PreholidayEffect])


    def test_v3_stop_exposure_arguments_and_sizing_cap(self) -> None:
        import importlib
        from types import SimpleNamespace
        from unittest.mock import patch

        module = importlib.import_module("strategies.preholiday_effect.strategy")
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
