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

from strategies.leveraged_etf_systematic_risk.strategy import LeveragedEtfSystematicRisk
from strategies.leveraged_etf_systematic_risk.strategy import LeveragedEtfSystematicRiskConfig
from strategies.leveraged_etf_systematic_risk.strategy import select_target


class LeveragedEtfSystematicRiskTests(unittest.TestCase):
    def test_signal_waits_for_full_sma_window(self) -> None:
        self.assertIsNone(select_target([100.0] * 199, 200))

    def test_signal_selects_sso_only_when_close_is_strictly_above_sma(self) -> None:
        self.assertEqual(select_target([100.0] * 199 + [101.0], 200), "RISK")
        self.assertEqual(select_target([100.0] * 200, 200), "DEFENSIVE")
        self.assertEqual(select_target([100.0] * 199 + [99.0], 200), "DEFENSIVE")

    def test_default_config_preserves_original_assets_and_alpaca_data_contract(self) -> None:
        path = Path(__file__).resolve().parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        markets = preset["backtest"]["markets"]
        venue = preset["backtest"]["venues"]["ALPACA"]

        self.assertEqual(strategy["risk_instrument_id"], "SSO:ARCA.ALPACA")
        self.assertEqual(strategy["defensive_instrument_id"], "SHY:NASDAQ.ALPACA")
        self.assertEqual(strategy["sma_period"], 200)
        self.assertEqual({item["instrument_id"] for item in markets}, {
            strategy["risk_instrument_id"],
            strategy["defensive_instrument_id"],
        })
        self.assertTrue(all(item["data_type"] == "bars" for item in markets))
        self.assertEqual(preset["backtest"]["days"], 365)
        self.assertEqual(venue["feed"], "iex")
        self.assertEqual(venue["adjustment"], "all")
        self.assertTrue(venue["use_regular_trading_hours"])

        LeveragedEtfSystematicRiskConfig(
            risk_instrument_id=InstrumentId.from_str(strategy["risk_instrument_id"]),
            risk_bar_type=BarType.from_str(strategy["risk_bar_type"]),
            defensive_instrument_id=InstrumentId.from_str(strategy["defensive_instrument_id"]),
            defensive_bar_type=BarType.from_str(strategy["defensive_bar_type"]),
            sma_period=strategy["sma_period"],
                        warmup_days=strategy["warmup_days"],
            evaluation_start_ns=1,
        )

    def test_package_exports_exactly_one_config_and_strategy_subclass(self) -> None:
        package = importlib.import_module("strategies.leveraged_etf_systematic_risk")
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(configs, [LeveragedEtfSystematicRiskConfig])
        self.assertEqual(strategies, [LeveragedEtfSystematicRisk])


    def test_v3_stop_exposure_arguments_and_sizing_cap(self) -> None:
        import importlib
        from types import SimpleNamespace
        from unittest.mock import patch

        module = importlib.import_module("strategies.leveraged_etf_systematic_risk.strategy")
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
