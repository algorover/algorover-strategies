from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import adaptive_moving_average_crossover_momentum_breakout as strategy_package
from strategies.adaptive_moving_average_crossover_momentum_breakout.strategy import (
    AdaptiveMovingAverageCrossoverMomentumBreakoutConfig,
)
from strategies.adaptive_moving_average_crossover_momentum_breakout.strategy import _AdaptiveLines
from strategies.adaptive_moving_average_crossover_momentum_breakout.strategy import _Ema
from strategies.adaptive_moving_average_crossover_momentum_breakout.strategy import crossover_action


class SignalRulesTest(unittest.TestCase):
    def test_reference_cross_above_adaptive_buys(self) -> None:
        self.assertEqual(crossover_action(10.0, 9.0, 10.0, 11.0), "BUY")
        self.assertEqual(crossover_action(10.0, 10.0, 10.0, 11.0), "BUY")

    def test_reference_cross_below_adaptive_sells(self) -> None:
        self.assertEqual(crossover_action(10.0, 11.0, 10.0, 9.0), "SELL")
        self.assertEqual(crossover_action(10.0, 10.0, 10.0, 9.0), "SELL")

    def test_non_crossing_bars_do_not_emit_actions(self) -> None:
        self.assertIsNone(crossover_action(10.0, 11.0, 9.0, 10.0))
        self.assertIsNone(crossover_action(10.0, 9.0, 11.0, 10.0))

    def test_ema_uses_first_value_seed_and_pine_alpha(self) -> None:
        ema = _Ema(3)
        self.assertEqual(ema.update_raw(10.0), 10.0)
        self.assertEqual(ema.update_raw(14.0), 12.0)

    def test_recursive_source_matches_fmz_first_two_bars(self) -> None:
        lines = _AdaptiveLines(1)
        first = lines.update_raw(8.0, 12.0, 6.0, 10.0)
        self.assertAlmostEqual(lines.ha_open or 0.0, 9.0)
        self.assertAlmostEqual(first[0], 9.0)
        self.assertAlmostEqual(first[1], 28.0 / 3.0)
        second = lines.update_raw(10.0, 14.0, 8.0, 12.0)
        self.assertAlmostEqual(lines.ha_open or 0.0, 10.0)
        self.assertAlmostEqual(second[0], 10.75)
        self.assertAlmostEqual(second[1], 34.0 / 3.0)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = AdaptiveMovingAverageCrossoverMomentumBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_length=55,
            initial_capital=5000.0,
            leverage=1.0,
            order_fraction=0.01,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
            warmup_days=14,
        )
        self.assertEqual(config.ema_length, 55)
        self.assertEqual(config.warmup_days, 14)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = AdaptiveMovingAverageCrossoverMomentumBreakoutConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.ema_length, 0)
        self.assertGreaterEqual(config.warmup_days * 24, config.ema_length * 6)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("adaptive_moving_average_crossover_momentum_breakout", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(
            descriptor.strategy_cls.__name__,
            "AdaptiveMovingAverageCrossoverMomentumBreakout",
        )
        self.assertEqual(
            descriptor.config_cls.__name__,
            "AdaptiveMovingAverageCrossoverMomentumBreakoutConfig",
        )

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            [
                "AdaptiveMovingAverageCrossoverMomentumBreakout",
                "AdaptiveMovingAverageCrossoverMomentumBreakoutConfig",
            ],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "adaptive-moving-average-crossover-momentum-breakout")


if __name__ == "__main__":
    unittest.main()
