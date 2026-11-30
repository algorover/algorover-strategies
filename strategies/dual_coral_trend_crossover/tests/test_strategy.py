from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_coral_trend_crossover.strategy import CoralTrendState
from strategies.dual_coral_trend_crossover.strategy import DualCoralTrendCrossover
from strategies.dual_coral_trend_crossover.strategy import DualCoralTrendCrossoverConfig
from strategies.dual_coral_trend_crossover.strategy import EmaState
from strategies.dual_coral_trend_crossover.strategy import crossed_above


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


class DualCoralTrendCrossoverTests(unittest.TestCase):
    def test_fmz_defaults_construct_strategy(self) -> None:
        config = DualCoralTrendCrossoverConfig(
            instrument_id=INSTRUMENT,
            bar_type=BAR_TYPE,
            smoothing_period_1=3,
            constant_d_1=0.2,
            smoothing_period_2=6,
            constant_d_2=0.2,
            warmup_days=12,
        )
        strategy = DualCoralTrendCrossover(config)
        self.assertEqual(strategy.config.smoothing_period_1, 3)
        self.assertEqual(strategy.config.constant_d_1, 0.2)
        self.assertEqual(strategy.config.smoothing_period_2, 6)
        self.assertEqual(strategy.config.constant_d_2, 0.2)

    def test_recursive_ema_uses_pine_initialization(self) -> None:
        ema = EmaState(period=3)
        self.assertEqual(ema.update(10.0), 10.0)
        self.assertEqual(ema.update(14.0), 12.0)
        self.assertEqual(ema.update(14.0), 13.0)

    def test_coral_trend_applies_two_ema_stages_and_constant(self) -> None:
        coral = CoralTrendState(period=3, constant_d=0.2)
        self.assertEqual(coral.update(10.0), 10.0)
        self.assertAlmostEqual(coral.update(14.0), 11.2)

    def test_crossover_is_long_only_and_requires_prior_values(self) -> None:
        self.assertFalse(crossed_above(None, None, 2.0, 1.0))
        self.assertTrue(crossed_above(1.0, 1.0, 2.0, 1.5))
        self.assertFalse(crossed_above(2.0, 1.0, 1.0, 2.0))
        self.assertFalse(crossed_above(2.0, 1.0, 3.0, 2.0))

    def test_insufficient_warmup_is_rejected(self) -> None:
        config = DualCoralTrendCrossoverConfig(
            instrument_id=INSTRUMENT,
            bar_type=BAR_TYPE,
            smoothing_period_1=3,
            smoothing_period_2=6,
            warmup_days=11,
        )
        with self.assertRaises(ValueError):
            DualCoralTrendCrossover(config)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = DualCoralTrendCrossoverConfig(**strategy_values)
        strategy = DualCoralTrendCrossover(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(strategy.config.instrument_id), market["instrument_id"])
        self.assertEqual(str(strategy.config.bar_type), market["bar_type"])
        self.assertEqual(strategy.config.instrument_id.venue.value, market["venue"])
        self.assertGreaterEqual(
            strategy.config.warmup_days,
            2 * max(strategy.config.smoothing_period_1, strategy.config.smoothing_period_2),
        )

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dual_coral_trend_crossover", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualCoralTrendCrossover)
        self.assertIs(descriptor.config_cls, DualCoralTrendCrossoverConfig)


if __name__ == "__main__":
    unittest.main()
