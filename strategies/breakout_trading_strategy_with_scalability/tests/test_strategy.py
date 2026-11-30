from __future__ import annotations

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.breakout_trading_strategy_with_scalability import __all__
from strategies.breakout_trading_strategy_with_scalability.strategy import BreakoutTradingStrategyWithScalability
from strategies.breakout_trading_strategy_with_scalability.strategy import BreakoutTradingStrategyWithScalabilityConfig
from strategies.breakout_trading_strategy_with_scalability.strategy import SwingBreakoutEngine
from strategies.breakout_trading_strategy_with_scalability.strategy import exit_target


class SignalTest(unittest.TestCase):
    def test_delayed_swing_high_requires_strict_dominance(self) -> None:
        engine = SwingBreakoutEngine(3)
        for high in (10.0, 9.0, 8.0, 7.0):
            signal = engine.update(high, high - 5.0, 6.0)
        self.assertEqual(signal.swing_high, 10.0)

        tied = SwingBreakoutEngine(3)
        for high in (10.0, 9.0, 10.0, 7.0):
            tied_signal = tied.update(high, high - 5.0, 6.0)
        self.assertIsNone(tied_signal.swing_high)

    def test_crossovers_are_strict_and_preserve_direction(self) -> None:
        long_engine = SwingBreakoutEngine(3)
        for high, close in ((10.0, 8.0), (9.0, 8.0), (8.0, 8.0), (7.0, 10.0)):
            equal_signal = long_engine.update(high, 5.0, close)
        self.assertIsNone(equal_signal.side)
        long_signal = long_engine.update(11.0, 6.0, 10.1)
        self.assertEqual(long_signal.side, OrderSide.BUY)

        short_engine = SwingBreakoutEngine(3)
        for low, close in ((5.0, 7.0), (6.0, 7.0), (7.0, 7.0), (8.0, 5.0)):
            equal_signal = short_engine.update(12.0, low, close)
        self.assertIsNone(equal_signal.side)
        short_signal = short_engine.update(11.0, 4.0, 4.9)
        self.assertEqual(short_signal.side, OrderSide.SELL)

    def test_targets_follow_current_close_and_position_direction(self) -> None:
        self.assertEqual(exit_target(100.0, OrderSide.BUY, 5.0), 105.0)
        self.assertEqual(exit_target(100.0, OrderSide.SELL, 5.0), 95.0)


class ConfigTest(unittest.TestCase):
    def test_explicit_config_uses_fmz_source_defaults(self) -> None:
        config = BreakoutTradingStrategyWithScalabilityConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            initial_capital=100000.0,
            order_fraction=0.1,
        )
        self.assertEqual(config.swing_lookback, 20)
        self.assertEqual(config.stop_target_percent, 5.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = BreakoutTradingStrategyWithScalabilityConfig(**strategy)
        self.assertGreaterEqual(config.swing_lookback, 3)
        self.assertGreater(config.stop_target_percent, 0.0)
        self.assertLess(config.stop_target_percent, 100.0)
        self.assertGreater(config.initial_capital, 0.0)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], strategy["instrument_id"])
        self.assertEqual(market["bar_type"], strategy["bar_type"])

    def test_managed_reversal_sizing_counts_current_and_reserved_exposure(self):
        config = BreakoutTradingStrategyWithScalabilityConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.9,
            max_equivalent_leverage=1.0,
        )
        strategy = BreakoutTradingStrategyWithScalability(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch(
                "strategies.breakout_trading_strategy_with_scalability.strategy.sizing_snapshot",
                return_value=(100.0, 20.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0, close_quantity=0.5)
        self.assertAlmostEqual(quantity.as_double(), 2.0)
        event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["event"], "order_sizing.approved")
        self.assertEqual(event["context"]["current_gross_exposure"], 20.0)

        rejecting = BreakoutTradingStrategyWithScalability(
            BreakoutTradingStrategyWithScalabilityConfig(
                instrument_id="BTCUSDT-PERP.BINANCE",
                bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
                initial_capital=100.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=0.6,
                max_equivalent_leverage=1.0,
            )
        )
        rejecting.instrument = strategy.instrument
        for snapshot in ((100.0, 100.0, 0.0), (100.0, 100.0, 100.0)):
            output = StringIO()
            with (
                patch(
                    "strategies.breakout_trading_strategy_with_scalability.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(rejecting._qty(10.0))
            rejection = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(rejection["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(rejection["error"]["effect"], "known_no_effect")

    def test_loss_stop_uses_actual_position_fill(self):
        config = BreakoutTradingStrategyWithScalabilityConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            initial_capital=100.0,
            order_fraction=0.1,
        )
        strategy = BreakoutTradingStrategyWithScalability(config)
        position = SimpleNamespace(avg_px_open=100.0, is_long=True, is_short=False)
        self.assertTrue(strategy._loss_exit_hit(87.0, position))
        self.assertFalse(strategy._loss_exit_hit(89.0, position))


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            [
                "BreakoutTradingStrategyWithScalability",
                "BreakoutTradingStrategyWithScalabilityConfig",
            ],
        )
        self.assertTrue(issubclass(BreakoutTradingStrategyWithScalabilityConfig, StrategyConfig))
        self.assertTrue(issubclass(BreakoutTradingStrategyWithScalability, Strategy))

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "breakout_trading_strategy_with_scalability",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertIs(descriptor.config_cls, BreakoutTradingStrategyWithScalabilityConfig)
        self.assertIs(descriptor.strategy_cls, BreakoutTradingStrategyWithScalability)


if __name__ == "__main__":
    unittest.main()
