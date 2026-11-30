from __future__ import annotations

import ast

from datetime import datetime
import json
from pathlib import Path
import unittest
from zoneinfo import ZoneInfo

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.overnight_anomaly.strategy import OvernightAnomalyConfig
from strategies.overnight_anomaly.strategy import is_closing_minute
from strategies.overnight_anomaly.strategy import is_opening_minute


NEW_YORK = ZoneInfo("America/New_York")


class OvernightAnomalyTests(unittest.TestCase):
    def test_opening_minute_handles_standard_and_daylight_time(self) -> None:
        summer = datetime(2026, 6, 1, 9, 30, tzinfo=NEW_YORK)
        winter = datetime(2026, 1, 2, 9, 30, tzinfo=NEW_YORK)
        self.assertTrue(is_opening_minute(int(summer.timestamp() * 1e9)))
        self.assertTrue(is_opening_minute(int(winter.timestamp() * 1e9)))
        self.assertFalse(is_opening_minute(int(summer.replace(minute=31).timestamp() * 1e9)))

    def test_closing_minute_handles_normal_and_early_close_sessions(self) -> None:
        normal = datetime(2026, 6, 1, 15, 59, tzinfo=NEW_YORK)
        independence_early = datetime(2026, 7, 2, 12, 59, tzinfo=NEW_YORK)
        thanksgiving_early = datetime(2025, 11, 28, 12, 59, tzinfo=NEW_YORK)
        self.assertTrue(is_closing_minute(int(normal.timestamp() * 1e9)))
        self.assertTrue(is_closing_minute(int(independence_early.timestamp() * 1e9)))
        self.assertTrue(is_closing_minute(int(thanksgiving_early.timestamp() * 1e9)))

    def test_default_preset_preserves_spy_close_to_open_and_zero_fee_boundary(self) -> None:
        path = Path(__file__).resolve().parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        venue = preset["backtest"]["venues"]["ALPACA"]
        self.assertEqual(strategy["instrument_id"], "SPY:ARCA.ALPACA")
        self.assertIn("-1-MINUTE-", strategy["bar_type"])
        self.assertEqual(venue["taker_fee_bps"], 0.0)
        OvernightAnomalyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
                        warmup_days=strategy["warmup_days"],
            evaluation_start_ns=1,
        )


    def test_v3_stop_exposure_arguments_and_sizing_cap(self) -> None:
        import importlib
        from types import SimpleNamespace
        from unittest.mock import patch

        module = importlib.import_module("strategies.overnight_anomaly.strategy")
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
