from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.chandelier_exit as package
from strategies.chandelier_exit.strategy import ChandelierCalculator
from strategies.chandelier_exit.strategy import ChandelierExitConfig
from strategies.chandelier_exit.strategy import ChandelierExitStrategy


class ChandelierExitTests(unittest.TestCase):
    def test_default_preset_backtest_matches_strategy_market(self):
        package_dir = Path(__file__).resolve().parents[1]
        preset = json.loads(
            (package_dir / "configs" / "default.json").read_text(encoding="utf-8"),
        )

        self.assertEqual(len(preset["backtest"]["markets"]), 1)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], preset["strategy"]["instrument_id"])
        self.assertEqual(market["bar_type"], preset["strategy"]["bar_type"])
        self.assertIn(market["venue"], preset["backtest"]["venues"])

    def test_config_uses_fmz_defaults(self):
        config = ChandelierExitConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL",
            ),
        )

        strategy = ChandelierExitStrategy(config)

        self.assertEqual(config.atr_period, 22)
        self.assertEqual(config.atr_multiplier, 3.0)
        self.assertTrue(config.use_close)
        self.assertEqual(config.warmup_days, 1)
        self.assertIsNotNone(strategy)

    def test_atr_uses_sma_seed_then_pine_rma_recurrence(self):
        calculator = ChandelierCalculator(
            atr_period=3,
            atr_multiplier=1.0,
            use_close=True,
        )

        first = calculator.update(high=11.0, low=9.0, close=10.0)
        second = calculator.update(high=13.0, low=10.0, close=12.0)
        third = calculator.update(high=15.0, low=11.0, close=14.0)
        fourth = calculator.update(high=16.0, low=13.0, close=15.0)

        self.assertIsNone(first.atr)
        self.assertIsNone(second.atr)
        self.assertAlmostEqual(third.atr or 0.0, 3.0)
        self.assertAlmostEqual(fourth.atr or 0.0, 3.0)

    def test_direction_reversals_preserve_strict_source_comparisons(self):
        calculator = ChandelierCalculator(
            atr_period=1,
            atr_multiplier=1.0,
            use_close=True,
        )

        initial = calculator.update(high=101.0, low=99.0, close=100.0)
        sell = calculator.update(high=91.0, low=89.0, close=90.0)
        hold = calculator.update(high=92.0, low=90.0, close=91.0)
        buy = calculator.update(high=111.0, low=109.0, close=110.0)

        self.assertEqual((initial.buy, initial.sell), (False, False))
        self.assertEqual((sell.buy, sell.sell), (False, True))
        self.assertEqual((hold.buy, hold.sell), (False, False))
        self.assertEqual((buy.buy, buy.sell), (True, False))

    def test_trailing_stops_use_previous_close_and_previous_stop(self):
        calculator = ChandelierCalculator(
            atr_period=1,
            atr_multiplier=1.0,
            use_close=True,
        )

        first = calculator.update(high=11.0, low=9.0, close=10.0)
        second = calculator.update(high=12.0, low=10.0, close=11.0)
        third = calculator.update(high=10.5, low=9.5, close=10.0)

        self.assertEqual(first.long_stop, 8.0)
        self.assertEqual(second.long_stop, 9.0)
        self.assertEqual(third.long_stop, 9.0)

    def test_close_extrema_differ_from_high_low_extrema(self):
        close_calculator = ChandelierCalculator(
            atr_period=2,
            atr_multiplier=1.0,
            use_close=True,
        )
        range_calculator = ChandelierCalculator(
            atr_period=2,
            atr_multiplier=1.0,
            use_close=False,
        )

        for calculator in (close_calculator, range_calculator):
            calculator.update(high=120.0, low=80.0, close=100.0)
            calculator.update(high=110.0, low=90.0, close=105.0)

        self.assertNotEqual(close_calculator._long_stop, range_calculator._long_stop)
        self.assertNotEqual(close_calculator._short_stop, range_calculator._short_stop)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [ChandelierExitConfig])
        self.assertEqual(strategies, [ChandelierExitStrategy])

    def test_chandelier_stop_cross_reduces_existing_side_before_capped_reentry(self):
        from types import MethodType, SimpleNamespace
        from unittest.mock import Mock, patch
        from strategies.chandelier_exit import strategy as module

        preset = json.loads((Path(__file__).resolve().parents[1] / "configs/default.json").read_text())["strategy"]
        for is_long in (True, False):
            with self.subTest(is_long=is_long):
                cfg = SimpleNamespace(**preset)
                calculator = ChandelierCalculator(atr_period=cfg.atr_period, atr_multiplier=cfg.atr_multiplier, use_close=cfg.use_close)
                for _ in range(cfg.atr_period + 1):
                    calculator.update(high=101.0, low=99.0, close=100.0)
                if not is_long:
                    calculator.update(high=91.0, low=89.0, close=90.0)
                price = 50.0 if is_long else 150.0
                scalar = lambda v: SimpleNamespace(as_double=lambda: v)
                bar = SimpleNamespace(bar_type=cfg.bar_type, high=scalar(price + 1),
                                      low=scalar(price - 1), close=scalar(price))
                stub = SimpleNamespace(
                    config=cfg, signal_bar_type=cfg.bar_type, calculator=calculator,
                    instrument=SimpleNamespace(multiplier=1.0, min_quantity=None, min_notional=None,
                                               make_qty=lambda raw, round_down: raw),
                    portfolio=SimpleNamespace(is_net_long=lambda _: is_long,
                                              is_net_short=lambda _: not is_long),
                    cache=object(), _has_pending=lambda: False,
                    close_all_positions=Mock(), submit_order=Mock(),
                )
                for method in ("_update", "_enter", "_qty"):
                    setattr(stub, method, MethodType(getattr(ChandelierExitStrategy, method), stub))
                cap = cfg.initial_capital * cfg.max_equivalent_leverage
                snapshot = SimpleNamespace(current_equity=cfg.initial_capital,
                                           current_gross_exposure=cap, reserved_open_order_exposure=0.0)
                with patch.object(module, "account_exposure_snapshot", return_value=snapshot):
                    ChandelierExitStrategy.on_bar(stub, bar)
                stub.close_all_positions.assert_called_once_with(cfg.instrument_id, reduce_only=True)
                stub.submit_order.assert_not_called()

    def test_current_core_budget_and_filled_or_reserved_exposure(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from strategies.chandelier_exit import strategy as module

        preset = json.loads((Path(__file__).resolve().parents[1] / "configs/default.json").read_text())["strategy"]
        cfg = SimpleNamespace(**preset)
        stub = SimpleNamespace(config=cfg, portfolio=object(), cache=object(),
                               instrument=SimpleNamespace(multiplier=2.0, min_quantity=None,
                                                          min_notional=None, make_qty=lambda raw, round_down: raw))
        equity = cfg.initial_capital / 2
        cap = equity * cfg.max_equivalent_leverage
        for gross, reserved in ((0.0, 0.0), (cap, 0.0), (0.0, cap)):
            with self.subTest(gross=gross, reserved=reserved):
                snapshot = SimpleNamespace(current_equity=equity, current_gross_exposure=gross,
                                           reserved_open_order_exposure=reserved)
                with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
                    quantity = ChandelierExitStrategy._qty(stub, 100.0)
                reader.assert_called_once_with(stub.portfolio, stub.cache, [cfg.instrument_id], fallback_price=100.0)
                if gross or reserved:
                    self.assertIsNone(quantity)
                else:
                    self.assertAlmostEqual(quantity, equity * cfg.leverage * cfg.order_fraction / 200.0)

    def test_compact_benchmark_is_bound_to_current_package(self):
        import sys
        from unittest.mock import patch
        package_dir = Path(__file__).resolve().parents[1]
        with patch.object(sys, "path", [str(package_dir.parents[1] / "scripts/publishing"), *sys.path]):
            from strategy_artifacts import core as artifacts
        manifest = json.loads((package_dir / "marketplace.json").read_text(encoding="utf-8"))
        # Runs are disposable local artifacts; the shipped compact evidence is authoritative.
        entries = artifacts.directory_entries(package_dir)
        artifacts.validate_v2_manifest(manifest, entries)


if __name__ == "__main__":
    unittest.main()
