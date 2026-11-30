from __future__ import annotations

import unittest
from decimal import Decimal

from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.black_scholes_volatility_adjusted_breakout import __all__
from strategies.black_scholes_volatility_adjusted_breakout import (
    BlackScholesVolatilityAdjustedBreakout,
)
from strategies.black_scholes_volatility_adjusted_breakout import (
    BlackScholesVolatilityAdjustedBreakoutConfig,
)
from strategies.black_scholes_volatility_adjusted_breakout.strategy import breakout_direction
from strategies.black_scholes_volatility_adjusted_breakout.strategy import breakout_levels
from strategies.black_scholes_volatility_adjusted_breakout.strategy import fixed_exit_levels
from strategies.black_scholes_volatility_adjusted_breakout.strategy import fixed_exit_triggered
from strategies.black_scholes_volatility_adjusted_breakout.strategy import (
    population_standard_deviation,
)
from strategies.black_scholes_volatility_adjusted_breakout.strategy import reversal_order_quantity
from strategies.black_scholes_volatility_adjusted_breakout.strategy import TrailingExitState


class CalculationTests(unittest.TestCase):
    def test_population_standard_deviation_matches_pine_window(self) -> None:
        self.assertAlmostEqual(population_standard_deviation([0.0, 2.0]), 1.0)

    def test_breakout_levels_use_previous_close(self) -> None:
        lower, upper, expected_move = breakout_levels(100.0, [0.0, 0.02])
        self.assertAlmostEqual(expected_move, 1.0)
        self.assertAlmostEqual(lower, 99.0)
        self.assertAlmostEqual(upper, 101.0)

    def test_signal_direction_and_ma_filter_match_source(self) -> None:
        self.assertEqual(
            breakout_direction(
                close=102.0,
                lower=99.0,
                upper=101.0,
                moving_average=100.0,
                use_ma_filter=True,
            ),
            OrderSide.BUY,
        )
        self.assertIsNone(
            breakout_direction(
                close=102.0,
                lower=99.0,
                upper=101.0,
                moving_average=103.0,
                use_ma_filter=True,
            )
        )
        self.assertEqual(
            breakout_direction(
                close=98.0,
                lower=99.0,
                upper=101.0,
                moving_average=100.0,
                use_ma_filter=True,
            ),
            OrderSide.SELL,
        )

    def test_fixed_exit_levels_preserve_long_and_short_percentages(self) -> None:
        self.assertEqual(fixed_exit_levels(100.0, OrderSide.BUY, 1.0, 2.0), (99.0, 102.0))
        self.assertEqual(fixed_exit_levels(100.0, OrderSide.SELL, 1.0, 2.0), (101.0, 98.0))

    def test_fixed_exit_checks_intrabar_high_and_low(self) -> None:
        self.assertTrue(
            fixed_exit_triggered(
                high=102.0,
                low=100.0,
                stop_price=99.0,
                take_price=102.0,
                side=OrderSide.BUY,
            )
        )

    def test_trailing_exit_requires_activation_before_following_watermark(self) -> None:
        state = TrailingExitState(OrderSide.BUY, entry_price=100.0, distance=2.0)
        self.assertFalse(state.update(high=101.0, low=99.0))
        self.assertFalse(state.update(high=104.0, low=103.0))
        self.assertTrue(state.update(high=105.0, low=102.5))

    def test_opposite_entry_quantity_reverses_to_one_source_entry(self) -> None:
        self.assertEqual(
            reversal_order_quantity(Decimal("-15"), OrderSide.BUY, 5.0),
            20.0,
        )
        self.assertEqual(
            reversal_order_quantity(Decimal("10"), OrderSide.BUY, 5.0),
            5.0,
        )


class PackageTests(unittest.TestCase):
    def test_config_preserves_source_defaults(self) -> None:
        config = BlackScholesVolatilityAdjustedBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=15000.0,
            order_fraction=0.1,
            max_total_exposure_fraction=0.6,
            max_equivalent_leverage=0.75,
        )
        self.assertEqual(config.chart_timeframe_minutes, 1)
        self.assertEqual(config.volatility_lookback, 20)
        self.assertEqual(config.stop_loss_pct, 1.0)
        self.assertEqual(config.take_profit_pct, 2.0)
        self.assertTrue(config.use_ma_filter)
        self.assertEqual(config.ma_length, 20)
        self.assertTrue(config.use_trailing_stop)
        self.assertEqual(config.trail_multiplier, 1.0)
        self.assertEqual(config.order_fraction, 0.1)
        self.assertEqual(config.max_total_exposure_fraction, 0.6)
        self.assertEqual(config.max_entries, 5)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            [
                "BlackScholesVolatilityAdjustedBreakout",
                "BlackScholesVolatilityAdjustedBreakoutConfig",
            ],
        )

    def test_local_discovery(self) -> None:
        resolved = resolve_strategy("black_scholes_volatility_adjusted_breakout", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(resolved.strategy_cls, BlackScholesVolatilityAdjustedBreakout)
        self.assertIs(resolved.config_cls, BlackScholesVolatilityAdjustedBreakoutConfig)


if __name__ == "__main__":
    unittest.main()
