import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_moving_average_pressure_rebound import (
    DualMovingAveragePressureRebound,
    DualMovingAveragePressureReboundConfig,
)
from strategies.dual_moving_average_pressure_rebound.strategy import entry_signal
from strategies.dual_moving_average_pressure_rebound.strategy import rebound_exit_signal


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = DualMovingAveragePressureReboundConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            long_sma_period=200,
            short_sma_period=10,
            rsi_period=3,
            rsi_threshold=30.0,
            stop_loss_pct=5.0,
            take_profit_pct=20.0,
        )
        strategy = DualMovingAveragePressureRebound(config)
        self.assertEqual(strategy.config.long_sma_period, 200)
        self.assertEqual(strategy.config.take_profit_pct, 20.0)

    def test_entry_signal_preserves_long_pullback_conditions(self):
        self.assertTrue(
            entry_signal(
                105.0,
                100.0,
                110.0,
                29.0,
                rsi_threshold=30.0,
                is_flat=True,
            ),
        )
        self.assertFalse(
            entry_signal(
                111.0,
                100.0,
                110.0,
                29.0,
                rsi_threshold=30.0,
                is_flat=True,
            ),
        )

    def test_rebound_exit_uses_strict_source_comparisons(self):
        self.assertTrue(
            rebound_exit_signal(108.0, 107.0, 109.0, is_long=True),
        )
        self.assertFalse(
            rebound_exit_signal(109.0, 107.0, 109.0, is_long=True),
        )

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_config = payload["strategy"]
        config = DualMovingAveragePressureReboundConfig(**strategy_config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(
            config.warmup_days * 24,
            config.long_sma_period,
        )

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "dual_moving_average_pressure_rebound",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualMovingAveragePressureRebound)
        self.assertIs(descriptor.config_cls, DualMovingAveragePressureReboundConfig)


if __name__ == "__main__":
    unittest.main()
