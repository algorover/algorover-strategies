from __future__ import annotations

from pathlib import Path

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from strategies.banknifty_supertrend_trading_strategy import BankNiftySupertrendStrategy
from strategies.banknifty_supertrend_trading_strategy import BankNiftySupertrendStrategyConfig
from strategies.banknifty_supertrend_trading_strategy.strategy import ExitRiskState
from strategies.banknifty_supertrend_trading_strategy.strategy import PineSupertrendState
from strategies.banknifty_supertrend_trading_strategy.strategy import direction_flip


class BankNiftySupertrendRulesTest(unittest.TestCase):
    def test_supertrend_waits_for_full_atr_period(self) -> None:
        state = PineSupertrendState(period=3, factor=1.0)
        self.assertIsNone(state.update(11.0, 9.0, 10.0))
        self.assertIsNone(state.update(12.0, 10.0, 11.0))
        self.assertEqual(state.update(13.0, 11.0, 12.0), (14.0, 1))

    def test_direction_flip_preserves_pine_signal_direction(self) -> None:
        self.assertEqual(direction_flip(1, -1), "LONG")
        self.assertEqual(direction_flip(-1, 1), "SHORT")
        self.assertIsNone(direction_flip(1, 1))
        self.assertIsNone(direction_flip(None, -1))

    def test_fixed_stop_levels_match_source_entry_price_offsets(self) -> None:
        long_risk = ExitRiskState("LONG", 1000.0, 100.0, None)
        self.assertFalse(long_risk.update(1050.0, 901.0))
        self.assertTrue(long_risk.update(1050.0, 900.0))
        short_risk = ExitRiskState("SHORT", 1000.0, 100.0, None)
        self.assertFalse(short_risk.update(1099.0, 950.0))
        self.assertTrue(short_risk.update(1100.0, 950.0))

    def test_trailing_exit_tracks_the_favorable_extreme(self) -> None:
        long_risk = ExitRiskState("LONG", 1000.0, None, 100.0)
        self.assertFalse(long_risk.update(1200.0, 1101.0))
        self.assertTrue(long_risk.update(1200.0, 1100.0))
        short_risk = ExitRiskState("SHORT", 1000.0, None, 100.0)
        self.assertFalse(short_risk.update(899.0, 800.0))
        self.assertTrue(short_risk.update(900.0, 800.0))

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.banknifty_supertrend_trading_strategy as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [BankNiftySupertrendStrategyConfig])
        self.assertEqual(strategies, [BankNiftySupertrendStrategy])

    def test_local_discovery_resolves_package(self) -> None:
        from algorover_backtest_core.discovery import resolve_strategy

        descriptor = resolve_strategy("banknifty_supertrend_trading_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, BankNiftySupertrendStrategy)
        self.assertIs(descriptor.config_cls, BankNiftySupertrendStrategyConfig)

    def test_invalid_indicator_parameters_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "ATR period"):
            PineSupertrendState(period=0, factor=3.0)
        with self.assertRaisesRegex(ValueError, "factor"):
            PineSupertrendState(period=50, factor=0.0)

    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000.0,
                leverage=10.0,
                order_fraction=0.1,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=10.0,
                price=100000.0,
                current_equity=100000.0,
                current_gross_exposure=900001.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000.0,
                leverage=10.0,
                order_fraction=0.1,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=10.0,
                price=100000.0,
                current_equity=100000.0,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=950000.0,
            )


if __name__ == "__main__":
    unittest.main()
