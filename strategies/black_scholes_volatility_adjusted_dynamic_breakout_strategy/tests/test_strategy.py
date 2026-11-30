from __future__ import annotations

import json
import math
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import PropertyMock, patch

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy
from nautilus_trader.model.objects import Quantity

from strategies.black_scholes_volatility_adjusted_dynamic_breakout_strategy import (
    BlackScholesVolatilityAdjustedDynamicBreakoutStrategy,
)
from strategies.black_scholes_volatility_adjusted_dynamic_breakout_strategy import (
    BlackScholesVolatilityAdjustedDynamicBreakoutStrategyConfig,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class BlackScholesVolatilityAdjustedDynamicBreakoutStrategyTest(unittest.TestCase):
    def _managed_strategy(self):
        config = BlackScholesVolatilityAdjustedDynamicBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=1.0,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BlackScholesVolatilityAdjustedDynamicBreakoutStrategy(config)
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_default_config_preserves_fmz_numeric_defaults(self) -> None:
        config = BlackScholesVolatilityAdjustedDynamicBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=1.0,
        )

        self.assertEqual(config.chart_res_minutes, 1)
        self.assertEqual(config.vol_lookback, 20)
        self.assertEqual(config.stop_loss_pct, 1.0)
        self.assertEqual(config.take_profit_pct, 2.0)
        self.assertEqual(config.order_fraction, 1.0)

    def test_thresholds_use_population_standard_deviation(self) -> None:
        returns = [0.01, -0.02, 0.03, -0.01]
        upper, lower = BlackScholesVolatilityAdjustedDynamicBreakoutStrategy._thresholds(
            previous_close=100.0,
            log_returns=returns,
            chart_res_minutes=1,
        )
        mean = sum(returns) / len(returns)
        population_std = math.sqrt(sum((value - mean) ** 2 for value in returns) / len(returns))

        self.assertAlmostEqual(upper, 100.0 * (1.0 + population_std))
        self.assertAlmostEqual(lower, 100.0 * (1.0 - population_std))

    def test_signal_uses_inequality_without_cross_requirement(self) -> None:
        config = BlackScholesVolatilityAdjustedDynamicBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            vol_lookback=2,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=1.0,
        )
        strategy = BlackScholesVolatilityAdjustedDynamicBreakoutStrategy(config)

        self.assertEqual(strategy._update_returns(100.0), (False, False))
        self.assertEqual(strategy._update_returns(101.0), (False, False))
        long_signal, short_signal = strategy._update_returns(104.0)

        self.assertTrue(long_signal)
        self.assertFalse(short_signal)

    def test_exit_prices_follow_current_close_for_both_sides(self) -> None:
        strategy_type = BlackScholesVolatilityAdjustedDynamicBreakoutStrategy

        self.assertEqual(
            strategy_type._exit_prices(100.0, OrderSide.BUY, 1.0, 2.0),
            (99.0, 102.0),
        )
        self.assertEqual(
            strategy_type._exit_prices(100.0, OrderSide.SELL, 1.0, 2.0),
            (101.0, 98.0),
        )

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.black_scholes_volatility_adjusted_dynamic_breakout_strategy as package

        concrete_configs = [
            value
            for value in vars(package).values()
            if isinstance(value, type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if isinstance(value, type)
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(
            concrete_configs,
            [BlackScholesVolatilityAdjustedDynamicBreakoutStrategyConfig],
        )
        self.assertEqual(
            concrete_strategies,
            [BlackScholesVolatilityAdjustedDynamicBreakoutStrategy],
        )

    def test_metadata_and_default_config_are_consistent(self) -> None:
        defaults = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())

        self.assertEqual(defaults["strategy"]["vol_lookback"], 28)
        self.assertEqual(defaults["strategy"]["stop_loss_pct"], 4.2)
        self.assertEqual(defaults["strategy"]["take_profit_pct"], 8.4)
        self.assertEqual(defaults["strategy"]["initial_capital"], 100000.0)
        self.assertEqual(defaults["strategy"]["max_equivalent_leverage"], 10.0)
        self.assertEqual(
            defaults["strategy"]["bar_type"],
            "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
        )

    def test_managed_sizing_rejects_filled_and_reserved_exposure(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with patch(
            "strategies.black_scholes_volatility_adjusted_dynamic_breakout_strategy.strategy.sizing_snapshot",
            return_value=(100.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._managed_quantity(10.0)
        self.assertEqual(quantity.as_double(), 10.0)
        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            output = StringIO()
            with patch(
                "strategies.black_scholes_volatility_adjusted_dynamic_breakout_strategy.strategy.sizing_snapshot",
                return_value=(100.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._managed_quantity(10.0))
            self.assertIn('"event":"order_sizing.rejected"', output.getvalue())

    def test_opposite_signal_closes_before_deferred_entry(self) -> None:
        strategy = self._managed_strategy()
        short = SimpleNamespace(
            is_net_long=lambda _instrument: False,
            is_net_short=lambda _instrument: True,
        )
        with (
            patch.object(BlackScholesVolatilityAdjustedDynamicBreakoutStrategy, "portfolio", new_callable=PropertyMock, return_value=short),
            patch.object(strategy, "cancel_all_orders") as cancel,
            patch.object(strategy, "close_all_positions") as close,
        ):
            self.assertTrue(strategy._reverse_if_needed(OrderSide.BUY))
        cancel.assert_called_once_with(strategy.config.instrument_id)
        close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
        self.assertEqual(strategy._pending_side, OrderSide.BUY)


if __name__ == "__main__":
    unittest.main()
