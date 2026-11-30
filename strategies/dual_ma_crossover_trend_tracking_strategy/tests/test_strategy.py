from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import dual_ma_crossover_trend_tracking_strategy as strategy_package
from strategies.dual_ma_crossover_trend_tracking_strategy.strategy import DualMaCrossoverTrendTrackingConfig
from strategies.dual_ma_crossover_trend_tracking_strategy.strategy import crossover_action
from strategies.dual_ma_crossover_trend_tracking_strategy.strategy import risk_exit_state


class SignalRulesTest(unittest.TestCase):
    def test_crossovers_preserve_long_and_short_direction(self) -> None:
        self.assertEqual(crossover_action(False, 11.0, 10.0, False), ("LONG", True))
        self.assertEqual(crossover_action(True, 9.0, 10.0, False), ("SHORT", False))

    def test_inversion_reverses_effective_direction(self) -> None:
        self.assertEqual(crossover_action(True, 11.0, 10.0, True), ("SHORT", False))
        self.assertEqual(crossover_action(False, 9.0, 10.0, True), ("LONG", True))

    def test_equal_emas_count_as_fast_above(self) -> None:
        self.assertEqual(crossover_action(False, 10.0, 10.0, False), ("LONG", True))


class RiskRulesTest(unittest.TestCase):
    def test_long_and_short_fixed_risk_exits_use_ticks(self) -> None:
        long_exit, _ = risk_exit_state(
            side="LONG", entry_price=100.0, high=101.0, low=97.9, tick_size=0.01,
            take_profit_ticks=1000, stop_loss_ticks=200, trailing_stop_ticks=200,
            trailing_offset_ticks=0, trailing_extreme=None,
        )
        short_exit, _ = risk_exit_state(
            side="SHORT", entry_price=100.0, high=102.1, low=99.0, tick_size=0.01,
            take_profit_ticks=1000, stop_loss_ticks=200, trailing_stop_ticks=200,
            trailing_offset_ticks=0, trailing_extreme=None,
        )
        self.assertTrue(long_exit)
        self.assertTrue(short_exit)

    def test_zero_trailing_offset_disables_trailing_exit(self) -> None:
        should_exit, extreme = risk_exit_state(
            side="LONG", entry_price=100.0, high=103.0, low=100.5, tick_size=0.01,
            take_profit_ticks=0, stop_loss_ticks=0, trailing_stop_ticks=200,
            trailing_offset_ticks=0, trailing_extreme=None,
        )
        self.assertFalse(should_exit)
        self.assertIsNone(extreme)

    def test_trailing_stop_activates_then_tracks_favorable_extreme(self) -> None:
        should_exit, extreme = risk_exit_state(
            side="LONG", entry_price=100.0, high=102.5, low=102.0, tick_size=0.01,
            take_profit_ticks=0, stop_loss_ticks=0, trailing_stop_ticks=200,
            trailing_offset_ticks=20, trailing_extreme=None,
        )
        self.assertTrue(should_exit)
        self.assertEqual(extreme, 102.5)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = DualMaCrossoverTrendTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_source="OPEN", fast_length=14, slow_source="OPEN", slow_length=21,
            trade_invert=False, take_profit_ticks=1000, stop_loss_ticks=200,
            trailing_stop_ticks=200, trailing_offset_ticks=0, warmup_days=2,
            initial_capital=5000.0, order_fraction=0.015013, max_total_exposure_fraction=0.018,
        )
        self.assertEqual((config.fast_length, config.slow_length), (14, 21))
        self.assertEqual(
            (config.take_profit_ticks, config.stop_loss_ticks, config.trailing_stop_ticks),
            (1000, 200, 200),
        )
        self.assertFalse(config.trade_invert)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = DualMaCrossoverTrendTrackingConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_length)
        self.assertGreaterEqual(config.trailing_offset_ticks, 0)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dual_ma_crossover_trend_tracking_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "DualMaCrossoverTrendTracking")
        self.assertEqual(descriptor.config_cls.__name__, "DualMaCrossoverTrendTrackingConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["DualMaCrossoverTrendTracking", "DualMaCrossoverTrendTrackingConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "dual-ma-crossover-trend-tracking-strategy")
        self.assertTrue(payload["version"])


if __name__ == "__main__":
    unittest.main()
