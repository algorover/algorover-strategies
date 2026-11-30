from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.zscore_momentum_atr import __all__
from strategies.zscore_momentum_atr.strategy import Candle
from strategies.zscore_momentum_atr.strategy import OpenLeg
from strategies.zscore_momentum_atr.strategy import RollingZScore
from strategies.zscore_momentum_atr.strategy import SourceSignal
from strategies.zscore_momentum_atr.strategy import TradeLevels
from strategies.zscore_momentum_atr.strategy import ZScoreMomentumAtrConfig
from strategies.zscore_momentum_atr.strategy import apply_entry_levels
from strategies.zscore_momentum_atr.strategy import exit_hit


class SourceDefaultsTest(unittest.TestCase):
    def test_explicit_config_preserves_source_defaults(self) -> None:
        config = ZScoreMomentumAtrConfig(
            instrument_id="ETH_USDT-PERP.BINANCE",
            bar_type="ETH_USDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL",
        )
        self.assertEqual(config.risk_reward, 2.0)
        self.assertEqual(config.zscore_length, 20)
        self.assertEqual(config.z1, 1.5)
        self.assertEqual(config.z2, 2.5)
        self.assertEqual(config.source, "Volume")
        self.assertEqual(config.atr_length, 14)
        self.assertEqual(config.atr_multiplier, 1.5)
        self.assertEqual(config.order_cash, 200.0)
        self.assertEqual(config.max_entries, 3)


class SignalTest(unittest.TestCase):
    def test_population_zscore_matches_pine_behavior(self) -> None:
        indicator = RollingZScore(3)
        self.assertIsNone(indicator.update(1.0))
        self.assertIsNone(indicator.update(2.0))
        self.assertAlmostEqual(indicator.update(3.0) or 0.0, 1.224744871391589)

    def test_long_signal_uses_atr_stop_and_wick_risk_for_target(self) -> None:
        signal = SourceSignal(
            zscore_length=2,
            z1=0.5,
            source="Volume",
            atr_length=2,
            atr_multiplier=1.5,
            risk_reward=2.0,
        )
        self.assertIsNone(signal.update(Candle(10.0, 11.0, 8.0, 9.0, 10.0)))
        levels = signal.update(Candle(8.5, 10.0, 7.0, 9.5, 20.0))
        self.assertIsNotNone(levels)
        assert levels is not None
        self.assertEqual(levels.side, 1)
        self.assertEqual(levels.stop, 7.0)
        self.assertEqual(levels.take_profit, 14.5)

    def test_short_signal_preserves_direction(self) -> None:
        signal = SourceSignal(
            zscore_length=2,
            z1=0.5,
            source="Volume",
            atr_length=2,
            atr_multiplier=1.0,
            risk_reward=2.0,
        )
        self.assertIsNone(signal.update(Candle(9.0, 11.0, 8.0, 10.0, 10.0)))
        levels = signal.update(Candle(10.5, 12.0, 8.0, 9.0, 20.0))
        self.assertIsNotNone(levels)
        assert levels is not None
        self.assertEqual(levels.side, -1)
        self.assertEqual(levels.stop, 12.0)
        self.assertEqual(levels.take_profit, 3.0)

    def test_fixed_long_exit_detects_stop_or_target(self) -> None:
        leg = OpenLeg(side=1, quantity=1.0, stop=95.0, take_profit=110.0)
        self.assertTrue(exit_hit(leg, Candle(100.0, 105.0, 94.0, 101.0, 1.0)))
        self.assertTrue(exit_hit(leg, Candle(100.0, 111.0, 99.0, 105.0, 1.0)))
        self.assertFalse(exit_hit(leg, Candle(100.0, 109.0, 96.0, 105.0, 1.0)))

    def test_repeated_entry_refreshes_shared_exit_levels(self) -> None:
        existing = [OpenLeg(side=1, quantity=1.0, stop=90.0, take_profit=120.0)]
        levels = TradeLevels(side=1, stop=95.0, take_profit=115.0)
        updated = apply_entry_levels(existing, levels, 2.0)
        self.assertEqual(len(updated), 2)
        self.assertEqual([leg.quantity for leg in updated], [1.0, 2.0])
        self.assertTrue(all(leg.stop == 95.0 for leg in updated))
        self.assertTrue(all(leg.take_profit == 115.0 for leg in updated))


class PackageContractTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        config = ZScoreMomentumAtrConfig(**strategy)
        self.assertEqual(str(config.instrument_id), preset["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(config.bar_type), preset["backtest"]["markets"][0]["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(__all__, ["ZScoreMomentumAtrConfig", "ZScoreMomentumAtrStrategy"])

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("zscore_momentum_atr", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(resolved.strategy_cls.__name__, "ZScoreMomentumAtrStrategy")
        self.assertEqual(resolved.config_cls.__name__, "ZScoreMomentumAtrConfig")


if __name__ == "__main__":
    unittest.main()
