from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_multi_interval_dynamic_stop_loss_take_profit_trading_system as strategy_package
from strategies.macd_multi_interval_dynamic_stop_loss_take_profit_trading_system.strategy import (
    MacdMultiIntervalDynamicStopLossTakeProfitTradingSystemConfig,
)
from strategies.macd_multi_interval_dynamic_stop_loss_take_profit_trading_system.strategy import (
    evaluate_long_bar,
)
from strategies.macd_multi_interval_dynamic_stop_loss_take_profit_trading_system.strategy import (
    initial_long_levels,
)
from strategies.macd_multi_interval_dynamic_stop_loss_take_profit_trading_system.strategy import (
    signal_direction,
)


class SignalRulesTest(unittest.TestCase):
    def test_macd_crosses_preserve_both_directions(self) -> None:
        self.assertEqual(signal_direction(-1.0, -0.5, 0.5, 0.1), "LONG")
        self.assertEqual(signal_direction(1.0, 0.5, -0.5, -0.1), "SHORT")
        self.assertIsNone(signal_direction(1.0, 0.5, 1.1, 0.6))

    def test_long_levels_preserve_percentage_defaults(self) -> None:
        self.assertEqual(initial_long_levels(100.0, 1.0, 2.0, 1.5), (99.0, 102.0, 98.5))

    def test_long_bar_uses_known_stop_before_raising_trail(self) -> None:
        should_exit, next_trail = evaluate_long_bar(
            low=99.5,
            high=101.5,
            fixed_stop=99.0,
            target=102.0,
            trailing_stop=98.5,
            trailing_stop_percent=1.5,
        )
        self.assertFalse(should_exit)
        self.assertAlmostEqual(next_trail, 99.9775)

        should_exit, _ = evaluate_long_bar(
            low=99.9,
            high=100.5,
            fixed_stop=99.0,
            target=102.0,
            trailing_stop=next_trail,
            trailing_stop_percent=1.5,
        )
        self.assertTrue(should_exit)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdMultiIntervalDynamicStopLossTakeProfitTradingSystemConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-12-HOUR-LAST-EXTERNAL"),
            fast_length=12,
            slow_length=26,
            signal_smoothing=9,
            stop_loss_percent=1.0,
            take_profit_percent=2.0,
            trailing_stop_percent=1.5,
            trade_size=1.0,
            warmup_days=18,
        )
        self.assertEqual(config.fast_length, 12)
        self.assertEqual(config.slow_length, 26)
        self.assertEqual(config.signal_smoothing, 9)
        self.assertEqual(config.stop_loss_percent, 1.0)
        self.assertEqual(config.take_profit_percent, 2.0)
        self.assertEqual(config.trailing_stop_percent, 1.5)
        self.assertEqual(config.trade_size, 1.0)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdMultiIntervalDynamicStopLossTakeProfitTradingSystemConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        required_bars = config.slow_length + config.signal_smoothing - 1
        self.assertGreaterEqual(config.warmup_days * 2, required_bars)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("macd_multi_interval_dynamic_stop_loss_take_profit_trading_system", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(
            descriptor.strategy_cls.__name__,
            "MacdMultiIntervalDynamicStopLossTakeProfitTradingSystem",
        )
        self.assertEqual(
            descriptor.config_cls.__name__,
            "MacdMultiIntervalDynamicStopLossTakeProfitTradingSystemConfig",
        )

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            [
                "MacdMultiIntervalDynamicStopLossTakeProfitTradingSystem",
                "MacdMultiIntervalDynamicStopLossTakeProfitTradingSystemConfig",
            ],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            payload["slug"],
            "macd-multi-interval-dynamic-stop-loss-take-profit-trading-system",
        )


if __name__ == "__main__":
    unittest.main()
