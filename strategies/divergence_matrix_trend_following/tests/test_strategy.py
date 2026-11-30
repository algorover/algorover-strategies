from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.divergence_matrix_trend_following as package
from strategies.divergence_matrix_trend_following.strategy import decide_target_size
from strategies.divergence_matrix_trend_following.strategy import DivergenceMatrixTrendFollowingConfig
from strategies.divergence_matrix_trend_following.strategy import round_to_cents
from strategies.divergence_matrix_trend_following.strategy import WilderRsi


class SourceBehaviorTest(unittest.TestCase):
    def test_source_numeric_defaults(self) -> None:
        config = DivergenceMatrixTrendFollowingConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
        )
        self.assertEqual(config.entry_size, 1.0)
        self.assertEqual(config.max_size, 10000.0)
        self.assertEqual(config.matrix_interval_percent, 2.0)
        self.assertEqual(config.matrix_price_overwrite, 0.0)
        self.assertEqual(config.adjustment_size, 1000.0)
        self.assertTrue(config.trade_short)
        self.assertEqual(config.rsi_period, 14)
        self.assertEqual(config.rsi_overbought, 65.0)
        self.assertEqual(config.rsi_oversold, 30.0)
        self.assertEqual(config.trend_rsi_period, 14)
        self.assertEqual(config.trend_rsi_overbought, 64.0)
        self.assertEqual(config.trend_rsi_oversold, 30.0)

    def test_wilder_rsi_warms_up_after_source_period(self) -> None:
        indicator = WilderRsi(3)
        self.assertIsNone(indicator.update(10.0))
        self.assertIsNone(indicator.update(11.0))
        self.assertIsNone(indicator.update(12.0))
        self.assertEqual(indicator.update(13.0), 100.0)

    def test_trend_reversal_changes_direction(self) -> None:
        decision = decide_target_size(
            position_size=-1.0,
            entry_size=1.0,
            max_size=10000.0,
            adjustment_size=1000.0,
            level=0,
            market_rsi=-2.0,
            trend_rsi=1,
            previous_trend_rsi=-1,
            trade_short=True,
            close=100.0,
            entry_price=95.0,
            matrix_price=1.9,
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.target_size, 1.0)
        self.assertEqual(decision.reason, "trend_reversal_up")

    def test_matrix_level_increases_long_on_oversold_pullback(self) -> None:
        decision = decide_target_size(
            position_size=1.0,
            entry_size=1.0,
            max_size=10000.0,
            adjustment_size=1000.0,
            level=-1,
            market_rsi=-1.0,
            trend_rsi=1,
            previous_trend_rsi=1,
            trade_short=True,
            close=98.0,
            entry_price=100.0,
            matrix_price=2.0,
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.target_size, 1001.0)
        self.assertEqual(decision.reason, "increase_long")

    def test_source_rounding_is_half_up(self) -> None:
        self.assertEqual(round_to_cents(1.005), 1.01)


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_config_and_one_strategy(self) -> None:
        exported = [getattr(package, name) for name in package.__all__]
        config_types = [item for item in exported if issubclass(item, StrategyConfig)]
        strategy_types = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(len(exported), 2)
        self.assertEqual(len(config_types), 1)
        self.assertEqual(len(strategy_types), 1)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DivergenceMatrixTrendFollowingConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.max_size, config.entry_size)
        self.assertGreater(config.warmup_days, config.trend_rsi_period)


if __name__ == "__main__":
    unittest.main()
