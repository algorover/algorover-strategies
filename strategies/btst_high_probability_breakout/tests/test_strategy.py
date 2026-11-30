from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from strategies.btst_high_probability_breakout import __all__
from strategies.btst_high_probability_breakout.strategy import BtstSignalModel
from strategies.btst_high_probability_breakout.strategy import BtstHighProbabilityBreakoutStrategy, BtstHighProbabilityBreakoutStrategyConfig


class BtstSignalModelTest(unittest.TestCase):
    def test_bullish_engulfing_enters_only_at_1500_with_two_to_three_percent_gain(self) -> None:
        model = BtstSignalModel()
        self.assertIsNone(model.update(13, 0, 100.0, 101.0, 98.0, 99.0))
        self.assertIsNone(model.update(14, 0, 101.0, 102.0, 99.0, 100.0))
        decision = model.update(15, 0, 99.0, 103.0, 98.0, 102.5)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertTrue(decision.bullish_engulfing)
        self.assertTrue(decision.selected)
        self.assertTrue(decision.buy)

    def test_three_white_soldiers_uses_hourly_source_bars(self) -> None:
        model = BtstSignalModel()
        model.update(13, 0, 98.0, 100.5, 97.5, 100.0)
        model.update(14, 0, 100.0, 101.0, 99.5, 100.5)
        decision = model.update(15, 0, 100.5, 103.1, 100.0, 103.0)
        assert decision is not None
        self.assertTrue(decision.three_white_soldiers)
        self.assertTrue(decision.buy)

    def test_source_morning_star_is_impossible(self) -> None:
        model = BtstSignalModel()
        model.update(13, 0, 101.0, 102.0, 99.0, 100.0)
        model.update(14, 0, 101.0, 102.0, 99.0, 100.0)
        decision = model.update(15, 0, 99.0, 103.0, 98.0, 102.5)
        assert decision is not None
        self.assertFalse(decision.morning_star)

    def test_hourly_resistance_update_makes_source_sell_unreachable(self) -> None:
        model = BtstSignalModel()
        model.update(13, 0, 100.0, 101.0, 99.0, 100.0)
        model.update(14, 0, 100.0, 101.0, 99.0, 100.0)
        decision = model.update(15, 0, 100.0, 105.0, 99.0, 104.0)
        assert decision is not None
        self.assertFalse(decision.sell)

    def test_overextension_uses_strict_source_boundaries(self) -> None:
        model = BtstSignalModel()
        model.update(13, 0, 100.0, 101.0, 99.0, 100.0)
        model.update(14, 0, 100.0, 101.0, 99.0, 100.0)
        at_boundary = model.update(15, 0, 100.0, 105.0, 99.0, 105.0)
        assert at_boundary is not None
        self.assertFalse(at_boundary.overextended)

        beyond_boundary = model.update(16, 0, 100.0, 105.1, 99.0, 105.1)
        assert beyond_boundary is not None
        self.assertTrue(beyond_boundary.overextended)


class PackageContractTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.btst_high_probability_breakout as package

        exported = [getattr(package, name) for name in __all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_defaults_and_marketplace_contract(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        self.assertEqual(defaults["strategy"]["selection_hour"], 15)
        self.assertEqual(defaults["strategy"]["selection_min_pct"], 0.49)
        self.assertEqual(defaults["strategy"]["selection_max_pct"], 2.1)
        self.assertEqual(defaults["strategy"]["overextended_max_pct"], 5.0)
        self.assertEqual(defaults["strategy"]["overextended_min_pct"], -10.0)
        self.assertEqual(defaults["strategy"]["order_fraction"], 0.3)

    def test_managed_fixed_unit_sizing_and_reduce_only_exit(self):
        config = BtstHighProbabilityBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str("HYPEUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=10000.0, leverage=10.0, order_fraction=0.3,
            max_total_exposure_fraction=0.3, max_equivalent_leverage=10.0,
        )
        strategy = BtstHighProbabilityBreakoutStrategy(config)
        strategy.instrument = SimpleNamespace(
            multiplier=1.0, min_quantity=None, min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with patch("strategies.btst_high_probability_breakout.strategy.sizing_snapshot", return_value=(10000.0, 0.0, 0.0)), redirect_stdout(output):
            quantity = strategy._managed_quantity(50.0)
        self.assertAlmostEqual(quantity.as_double(), 1.0)
        self.assertIn('"event":"order_sizing.approved"', output.getvalue())
        source = (Path(__file__).parents[1] / "strategy.py").read_text()
        self.assertIn("def _loss_stop_hit(self, close: float)", source)
        self.assertIn("close_all_positions(self.config.instrument_id, reduce_only=True)", source)


if __name__ == "__main__":
    unittest.main()
