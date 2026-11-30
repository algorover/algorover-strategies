import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.bugra_dual_kinetic_moving_average import (
    BugraDualKineticMovingAverageStrategy,
    BugraDualKineticMovingAverageStrategyConfig,
)


PACKAGE_DIR = Path(__file__).resolve().parents[1]
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct(self):
        config = BugraDualKineticMovingAverageStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            period=5,
            percent=1.0,
            initial_capital=100000.0, leverage=1.0, order_fraction=0.1,
            max_total_exposure_fraction=0.1, max_equivalent_leverage=1.0,
        )
        strategy = BugraDualKineticMovingAverageStrategy(config)
        self.assertEqual(strategy.config.period, 5)
        self.assertEqual(strategy.config.percent, 1.0)

    def test_var_and_ott_crosses_preserve_long_only_direction(self):
        config = BugraDualKineticMovingAverageStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            period=2,
            percent=1.0,
            initial_capital=100000.0, leverage=1.0, order_fraction=0.1,
            max_total_exposure_fraction=0.1, max_equivalent_leverage=1.0,
        )
        strategy = BugraDualKineticMovingAverageStrategy(config)
        signals = [
            strategy._advance_close(close, trade=True)
            for close in [100.0, 101.0, 102.0, 80.0, 79.0, 100.0]
        ]
        self.assertIn((False, True), signals)
        self.assertIn((True, False), signals)
        self.assertNotIn((True, True), signals)

    def test_flat_prices_match_pine_nz_seed_behavior(self):
        config = BugraDualKineticMovingAverageStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000.0, leverage=1.0, order_fraction=0.1,
            max_total_exposure_fraction=0.1, max_equivalent_leverage=1.0,
        )
        strategy = BugraDualKineticMovingAverageStrategy(config)
        for _ in range(6):
            self.assertEqual(strategy._advance_close(100.0, trade=True), (False, False))
        self.assertEqual(strategy._var_value, 0.0)
        self.assertEqual(strategy._previous_ott, 0.0)

    def test_default_preset_is_loadable_and_consistent(self):
        preset = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text())
        strategy_data = preset["strategy"]
        instrument_id = InstrumentId.from_str(strategy_data["instrument_id"])
        bar_type = BarType.from_str(strategy_data["bar_type"])
        config = BugraDualKineticMovingAverageStrategyConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            period=strategy_data["period"],
            percent=strategy_data["percent"],
            initial_capital=strategy_data["initial_capital"],
            leverage=strategy_data["leverage"],
            order_fraction=strategy_data["order_fraction"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
            warmup_days=strategy_data["warmup_days"],
        )
        BugraDualKineticMovingAverageStrategy(config)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], strategy_data["instrument_id"])
        self.assertEqual(market["bar_type"], strategy_data["bar_type"])
        self.assertTrue(
            strategy_data["bar_type"].startswith(f"{strategy_data['instrument_id']}-"),
        )

    def test_managed_sizing_and_protective_exit(self):
        config = BugraDualKineticMovingAverageStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"), bar_type=BAR_TYPE,
            initial_capital=100000.0, leverage=1.0, order_fraction=0.1,
            max_total_exposure_fraction=0.1, max_equivalent_leverage=1.0,
        )
        strategy = BugraDualKineticMovingAverageStrategy(config)
        strategy.instrument = SimpleNamespace(
            multiplier=1.0, min_quantity=None, min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with patch("strategies.bugra_dual_kinetic_moving_average.strategy.sizing_snapshot", return_value=(100000.0, 0.0, 0.0)), redirect_stdout(output):
            quantity = strategy._quantity(50000.0)
        self.assertAlmostEqual(quantity.as_double(), 0.2)
        self.assertIn('"event":"order_sizing.approved"', output.getvalue())
        source = (PACKAGE_DIR / "strategy.py").read_text()
        self.assertIn("def _loss_stop_hit(self, close: float)", source)
        self.assertIn("close_all_positions(self.config.instrument_id, reduce_only=True)", source)

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "bugra_dual_kinetic_moving_average",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertIs(descriptor.strategy_cls, BugraDualKineticMovingAverageStrategy)
        self.assertIs(descriptor.config_cls, BugraDualKineticMovingAverageStrategyConfig)


if __name__ == "__main__":
    unittest.main()
