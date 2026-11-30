import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
import strategies.dual_moving_average_crossover_optimized_stop_loss as strategy_package
from strategies.dual_moving_average_crossover_optimized_stop_loss import (
    DualMovingAverageCrossoverOptimizedStopLoss,
    DualMovingAverageCrossoverOptimizedStopLossConfig,
)


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class StrategyTests(unittest.TestCase):
    def _config(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            "fast_length": 3,
            "slow_length": 5,
            "stop_loss_multiplier": 0.1,
        }
        values.update(overrides)
        return DualMovingAverageCrossoverOptimizedStopLossConfig(**values)

    def test_fmz_defaults_construct_explicitly(self):
        config = DualMovingAverageCrossoverOptimizedStopLossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=9,
            slow_length=14,
            stop_loss_multiplier=0.1,
        )
        strategy = DualMovingAverageCrossoverOptimizedStopLoss(config)
        self.assertEqual(strategy.config.fast_length, 9)
        self.assertEqual(strategy.config.slow_length, 14)
        self.assertEqual(strategy.config.stop_loss_multiplier, 0.1)

    def test_package_exports_exactly_one_strategy_pair(self):
        self.assertEqual(
            strategy_package.__all__,
            [
                "DualMovingAverageCrossoverOptimizedStopLoss",
                "DualMovingAverageCrossoverOptimizedStopLossConfig",
            ],
        )
        self.assertTrue(issubclass(DualMovingAverageCrossoverOptimizedStopLoss, Strategy))
        self.assertTrue(issubclass(DualMovingAverageCrossoverOptimizedStopLossConfig, StrategyConfig))

    def test_sma_cross_signals_preserve_long_only_direction(self):
        strategy = DualMovingAverageCrossoverOptimizedStopLoss(self._config())
        signals = [strategy._advance(close, trade=True) for close in [5, 4, 3, 2, 1, 2, 3, 4]]
        self.assertEqual(signals[-1], (True, False))

        signals = [strategy._advance(close, trade=True) for close in [3, 2, 1]]
        self.assertEqual(signals[-1], (False, True))

    def test_stop_uses_entry_fill_price_and_bar_low(self):
        from strategies.dual_moving_average_crossover_optimized_stop_loss.strategy import _stop_breached

        self.assertFalse(_stop_breached(100.0, 90.01, 0.1))
        self.assertTrue(_stop_breached(100.0, 90.0, 0.1))

    def test_rejects_inconsistent_parameters(self):
        with self.assertRaisesRegex(ValueError, "fast_length"):
            DualMovingAverageCrossoverOptimizedStopLoss(
                self._config(fast_length=5, slow_length=5),
            )

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        instrument_id = InstrumentId.from_str(strategy_values["instrument_id"])
        bar_type = BarType.from_str(strategy_values["bar_type"])
        config = DualMovingAverageCrossoverOptimizedStopLossConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            fast_length=strategy_values["fast_length"],
            slow_length=strategy_values["slow_length"],
            stop_loss_multiplier=strategy_values["stop_loss_multiplier"],
            warmup_days=strategy_values["warmup_days"],
            initial_capital=strategy_values["initial_capital"],
            leverage=strategy_values["leverage"],
            order_fraction=strategy_values["order_fraction"],
            max_equivalent_leverage=strategy_values["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_values["max_total_exposure_fraction"],
        )
        DualMovingAverageCrossoverOptimizedStopLoss(config)
        self.assertTrue(strategy_values["bar_type"].startswith(f"{instrument_id}-"))
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days, config.slow_length)

    def test_marketplace_version_is_assigned_version(self):
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertRegex(payload["version"], r"^\d+\.\d+\.\d+$")
        self.assertEqual(payload["slug"], "dual-moving-average-crossover-optimized-stop-loss")

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "dual_moving_average_crossover_optimized_stop_loss",
        )
        self.assertIs(descriptor.strategy_cls, DualMovingAverageCrossoverOptimizedStopLoss)
        self.assertIs(descriptor.config_cls, DualMovingAverageCrossoverOptimizedStopLossConfig)


if __name__ == "__main__":
    unittest.main()
