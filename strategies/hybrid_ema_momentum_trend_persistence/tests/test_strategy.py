import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.hybrid_ema_momentum_trend_persistence import (
    HybridEmaMomentumTrendPersistence,
)
from strategies.hybrid_ema_momentum_trend_persistence import (
    HybridEmaMomentumTrendPersistenceConfig,
)
from strategies.hybrid_ema_momentum_trend_persistence.strategy import _cross_over
from strategies.hybrid_ema_momentum_trend_persistence.strategy import _cross_under


class HybridEmaMomentumTrendPersistenceTests(unittest.TestCase):
    def test_fmz_source_defaults_are_preserved_by_explicit_config(self):
        config = HybridEmaMomentumTrendPersistenceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL",
            ),
        )

        self.assertEqual(config.fast_ema_period, 21)
        self.assertEqual(config.slow_ema_period, 55)
        self.assertEqual(config.trend_ema_period, 200)
        self.assertEqual(config.atr_period, 14)
        self.assertEqual(config.atr_ema_period, 48)
        self.assertEqual(config.rsi_period, 14)
        self.assertEqual(config.rsi_ema_period, 14)
        self.assertEqual(config.volume_ema_period, 20)
        self.assertEqual(config.supertrend_factor, 3.0)
        self.assertEqual(config.supertrend_atr_period, 14)
        self.assertEqual(config.cooldown_minutes, 360)
        self.assertEqual(config.rsi_entry_offset, 10.0)
        self.assertEqual(config.rsi_exit_offset, 15.0)
        self.assertEqual(config.volume_multiplier, 1.5)
        self.assertEqual(config.supertrend_exit_multiplier, 0.98)
        self.assertEqual(config.stop_loss_pct, 8.0)
        self.assertEqual(config.order_fraction, 0.00061133)

    def test_cross_helpers_match_pine_inclusive_previous_bar_rules(self):
        self.assertTrue(_cross_over(2.0, 1.0, (1.0, 1.0)))
        self.assertFalse(_cross_over(2.0, 1.0, (2.0, 1.0)))
        self.assertTrue(_cross_under(1.0, 2.0, (1.0, 1.0)))
        self.assertFalse(_cross_under(1.0, 2.0, (1.0, 2.0)))

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_config = payload["strategy"]
        config = HybridEmaMomentumTrendPersistenceConfig(
            **{
                **raw_config,
                "instrument_id": InstrumentId.from_str(raw_config["instrument_id"]),
                "bar_type": BarType.from_str(raw_config["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertLess(config.fast_ema_period, config.slow_ema_period)
        self.assertGreaterEqual(config.warmup_days * 12, config.trend_ema_period)

    def test_local_discovery_resolves_exact_package_exports(self):
        descriptor = resolve_strategy(
            "hybrid_ema_momentum_trend_persistence",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.config_cls, HybridEmaMomentumTrendPersistenceConfig)
        self.assertIs(descriptor.strategy_cls, HybridEmaMomentumTrendPersistence)

    def test_marketplace_keeps_assigned_version(self):
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))

        self.assertTrue(payload["version"])
        self.assertEqual(payload["slug"], "hybrid-ema-momentum-trend-persistence")


if __name__ == "__main__":
    unittest.main()
