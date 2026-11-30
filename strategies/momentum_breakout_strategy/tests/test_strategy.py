from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import momentum_breakout_strategy as strategy_package
from strategies.momentum_breakout_strategy.strategy import MomentumBreakoutStrategyConfig
from strategies.momentum_breakout_strategy.strategy import entry_signal
from strategies.momentum_breakout_strategy.strategy import exit_levels


class SignalRulesTest(unittest.TestCase):
    def test_each_source_rule_can_enter_when_flat(self) -> None:
        cases = [
            entry_signal(1.0, 1.0, 1.1, 1.0, -0.2, -0.1, 100.0, 100.0, 10.0, True),
            entry_signal(0.9, 1.0, 0.9, 1.0, -0.2, 0.1, 100.0, 100.0, 10.0, True),
            entry_signal(0.9, 1.0, 0.9, 1.0, -0.2, -0.1, 100.0, 110.01, 10.0, True),
        ]
        self.assertEqual(cases, [True, True, True])

    def test_pump_threshold_is_strict_and_open_position_does_not_add(self) -> None:
        self.assertFalse(
            entry_signal(0.9, 1.0, 0.9, 1.0, -0.2, -0.1, 100.0, 110.0, 10.0, True)
        )
        self.assertFalse(
            entry_signal(1.0, 1.0, 1.1, 1.0, -0.2, 0.1, 100.0, 120.0, 10.0, False)
        )

    def test_exit_levels_use_entry_price(self) -> None:
        self.assertEqual(exit_levels(100.0, 10.0, 45.0), (90.0, 145.0))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MomentumBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=5,
            slow_length=12,
            base_length=50,
            macd_signal_length=9,
            macd_fast_length=12,
            macd_slow_length=26,
            gain_pct=10.0,
            stop_loss_pct=10.0,
            take_profit_pct=45.0,
            order_quantity=1.0,
            warmup_days=50,
        )
        self.assertEqual(
            (
                config.fast_length,
                config.slow_length,
                config.base_length,
                config.macd_signal_length,
                config.macd_fast_length,
                config.macd_slow_length,
                config.gain_pct,
                config.stop_loss_pct,
                config.take_profit_pct,
            ),
            (5, 12, 50, 9, 12, 26, 10.0, 10.0, 45.0),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MomentumBreakoutStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertLess(config.macd_fast_length, config.macd_slow_length)
        required_bars = max(
            config.base_length,
            config.slow_length,
            config.macd_slow_length + config.macd_signal_length - 1,
        )
        self.assertGreaterEqual(config.warmup_days, required_bars)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("momentum_breakout_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(descriptor.strategy_cls.__name__, "MomentumBreakoutStrategy")
        self.assertEqual(descriptor.config_cls.__name__, "MomentumBreakoutStrategyConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MomentumBreakoutStrategy", "MomentumBreakoutStrategyConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "momentum-breakout-strategy")


if __name__ == "__main__":
    unittest.main()
