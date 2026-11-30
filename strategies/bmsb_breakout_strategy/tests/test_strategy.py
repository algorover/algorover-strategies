from __future__ import annotations

import json
from pathlib import Path
import re
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy

from strategies.bmsb_breakout_strategy import BmsbBreakoutStrategy
from strategies.bmsb_breakout_strategy import BmsbBreakoutStrategyConfig
from strategies.bmsb_breakout_strategy.strategy import _PineMovingAverages


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class BmsbBreakoutStrategyTest(unittest.TestCase):
    def test_default_config_preserves_fmz_numeric_defaults(self) -> None:
        config = BmsbBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.3,
            max_equivalent_leverage=1.0,
        )

        self.assertEqual(config.sma_length, 20)
        self.assertEqual(config.ema_length, 21)
        self.assertEqual(config.order_fraction, 0.3)
        self.assertEqual(config.stop_loss_pct, 8)
        self.assertEqual(config.max_hold_bars, 168)
        self.assertEqual(config.warmup_days, 2)

    def test_moving_averages_match_source_recursions(self) -> None:
        averages = _PineMovingAverages(sma_length=3, ema_length=3)

        self.assertEqual(averages.update(1.0), (None, 1.0))
        self.assertEqual(averages.update(2.0), (None, 1.5))
        self.assertEqual(averages.update(3.0), (2.0, 2.25))
        self.assertEqual(averages.update(4.0), (3.0, 3.125))

    def test_cross_signals_require_true_crossings(self) -> None:
        signals = BmsbBreakoutStrategy._cross_signals(99.0, 100.0, 98.0, 101.0, 100.5, 99.0)
        self.assertEqual(signals, (True, False))

        signals = BmsbBreakoutStrategy._cross_signals(101.0, 100.0, 100.0, 99.0, 100.0, 99.5)
        self.assertEqual(signals, (False, True))

        signals = BmsbBreakoutStrategy._cross_signals(101.0, 100.0, 99.0, 102.0, 101.0, 100.0)
        self.assertEqual(signals, (False, False))

    def test_first_ready_bar_cannot_emit_a_cross(self) -> None:
        signals = BmsbBreakoutStrategy._cross_signals(None, None, None, 101.0, 100.0, 99.0)
        self.assertEqual(signals, (False, False))

    def test_later_sell_branch_wins_when_both_signals_are_true(self) -> None:
        self.assertEqual(BmsbBreakoutStrategy._signal_side(True, True), OrderSide.SELL)
        self.assertEqual(BmsbBreakoutStrategy._signal_side(True, False), OrderSide.BUY)
        self.assertIsNone(BmsbBreakoutStrategy._signal_side(False, False))

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.bmsb_breakout_strategy as package

        concrete_configs = [
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, StrategyConfig) and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, Strategy) and value is not Strategy
        ]

        self.assertEqual(concrete_configs, [BmsbBreakoutStrategyConfig])
        self.assertEqual(concrete_strategies, [BmsbBreakoutStrategy])
        self.assertEqual(package.__all__, ["BmsbBreakoutStrategy", "BmsbBreakoutStrategyConfig"])

    def test_metadata_and_default_config_are_consistent(self) -> None:
        defaults = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())

        self.assertEqual(defaults["strategy"]["sma_length"], 75)
        self.assertEqual(defaults["strategy"]["ema_length"], 109)
        self.assertEqual(defaults["strategy"]["max_equivalent_leverage"], 10.0)
        self.assertEqual(
            defaults["strategy"]["bar_type"],
            "HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
        )

    def test_python_sources_are_english_only(self) -> None:
        cjk = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
        source_files = sorted(PACKAGE_ROOT.rglob("*.py"))

        self.assertTrue(source_files)
        for source_file in source_files:
            self.assertIsNone(cjk.search(source_file.read_text()), source_file)

    def test_local_discovery_resolves_managed_strategy(self) -> None:
        descriptor = resolve_strategy("bmsb_breakout_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, BmsbBreakoutStrategy)
        self.assertIs(descriptor.config_cls, BmsbBreakoutStrategyConfig)

    def _managed_strategy(self) -> BmsbBreakoutStrategy:
        strategy = BmsbBreakoutStrategy(
            BmsbBreakoutStrategyConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                initial_capital=100.0,
                leverage=2.0,
                order_fraction=0.3,
                max_total_exposure_fraction=0.6,
                max_equivalent_leverage=2.0,
            ),
        )
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_counts_current_gross_and_reserved_exposure(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch("strategies.bmsb_breakout_strategy.strategy.sizing_snapshot", return_value=(100.0, 0.0, 0.0)),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 3.0)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["context"]["target_notional"], 60.0)

        for snapshot in ((100.0, 200.0, 0.0), (100.0, 0.0, 200.0)):
            output = StringIO()
            with (
                patch("strategies.bmsb_breakout_strategy.strategy.sizing_snapshot", return_value=snapshot),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._qty(10.0))
            payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")

    def test_marketplace_declares_public_runtime_cap_and_private_envelope(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        parameters = {item["name"]: item for item in marketplace["parameter_definitions"]}
        self.assertEqual(parameters["max_equivalent_leverage"]["role"], "public_runtime")
        self.assertTrue(parameters["max_equivalent_leverage"]["editable"])
        self.assertEqual(parameters["max_total_exposure_fraction"]["role"], "strategy_private")
        self.assertFalse(parameters["max_total_exposure_fraction"]["editable"])


if __name__ == "__main__":
    unittest.main()
