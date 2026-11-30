from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.atr_based_dynamic_stop_loss_strategy as package
from strategies.atr_based_dynamic_stop_loss_strategy.strategy import AtrBasedDynamicStopLossStrategy
from strategies.atr_based_dynamic_stop_loss_strategy.strategy import AtrBasedDynamicStopLossStrategyConfig
from strategies.atr_based_dynamic_stop_loss_strategy.strategy import open_trade_state
from strategies.atr_based_dynamic_stop_loss_strategy.strategy import update_signal_state
from strategies.atr_based_dynamic_stop_loss_strategy.strategy import update_trade_state


class AtrBasedDynamicStopLossStrategyTests(unittest.TestCase):
    def test_explicit_config_uses_representable_fmz_defaults(self):
        config = AtrBasedDynamicStopLossStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_ema_period=5,
            slow_ema_period=20,
            atr_period=14,
            stop_atr_multiple=1.5,
            take_profit_atr_multiple=3.0,
            full_quantity=2.0,
            partial_quantity=1.0,
            warmup_days=20,
            initial_capital=10000,
            order_fraction=1.0,
        )

        self.assertEqual(config.fast_ema_period, 5)
        self.assertEqual(config.slow_ema_period, 20)
        self.assertEqual(config.atr_period, 14)
        self.assertEqual(config.stop_atr_multiple, 1.5)
        self.assertEqual(config.take_profit_atr_multiple, 3.0)
        self.assertEqual(config.full_quantity, 2.0)
        self.assertEqual(config.partial_quantity, 1.0)

    def test_signal_helper_detects_only_fast_ema_cross_up(self):
        previous = update_signal_state(
            high=101.0,
            low=99.0,
            close=100.0,
            fast_period=5,
            slow_period=20,
            atr_period=14,
            previous=None,
        )
        rising = update_signal_state(
            high=111.0,
            low=99.0,
            close=110.0,
            fast_period=5,
            slow_period=20,
            atr_period=14,
            previous=previous,
        )

        self.assertTrue(rising.crossed_up)
        self.assertGreater(rising.fast_ema, rising.slow_ema)

    def test_trade_levels_partial_profit_and_remaining_stop_match_source(self):
        opened = open_trade_state(
            midpoint=100.0,
            atr=10.0,
            stop_atr_multiple=1.5,
            take_profit_atr_multiple=3.0,
        )
        partial = update_trade_state(
            midpoint=131.0,
            current_atr=8.0,
            state=opened,
            full_quantity=2.0,
            partial_quantity=1.0,
        )

        self.assertEqual(opened.stop_price, 85.0)
        self.assertEqual(opened.take_profit_price, 130.0)
        self.assertTrue(partial.take_partial_profit)
        self.assertEqual(partial.exit_quantity, 1.0)
        self.assertIsNotNone(partial.state)
        assert partial.state is not None
        self.assertEqual(partial.state.atr_down, 120.0)
        self.assertEqual(partial.state.atr_current, 130.0)
        self.assertEqual(partial.state.atr_up, 140.0)

        stopped = update_trade_state(
            midpoint=119.0,
            current_atr=8.0,
            state=partial.state,
            full_quantity=2.0,
            partial_quantity=1.0,
        )
        self.assertIsNone(stopped.state)
        self.assertEqual(stopped.exit_quantity, 1.0)

    def test_stop_before_partial_profit_exits_full_source_quantity(self):
        opened = open_trade_state(
            midpoint=100.0,
            atr=10.0,
            stop_atr_multiple=1.5,
            take_profit_atr_multiple=3.0,
        )
        stopped = update_trade_state(
            midpoint=84.0,
            current_atr=9.0,
            state=opened,
            full_quantity=2.0,
            partial_quantity=1.0,
        )

        self.assertIsNone(stopped.state)
        self.assertEqual(stopped.exit_quantity, 2.0)
        self.assertFalse(stopped.take_partial_profit)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = AtrBasedDynamicStopLossStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            fast_ema_period=strategy_data["fast_ema_period"],
            slow_ema_period=strategy_data["slow_ema_period"],
            atr_period=strategy_data["atr_period"],
            stop_atr_multiple=strategy_data["stop_atr_multiple"],
            take_profit_atr_multiple=strategy_data["take_profit_atr_multiple"],
            full_quantity=strategy_data["full_quantity"],
            partial_quantity=strategy_data["partial_quantity"],
            warmup_days=strategy_data["warmup_days"],
            initial_capital=strategy_data["initial_capital"],
            leverage=strategy_data["leverage"],
            order_fraction=strategy_data["order_fraction"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertLess(config.fast_ema_period, config.slow_ema_period)
        self.assertGreaterEqual(config.warmup_days, config.slow_ema_period)
        self.assertLessEqual(config.partial_quantity, config.full_quantity)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy_data["bar_type"])

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [AtrBasedDynamicStopLossStrategyConfig])
        self.assertEqual(strategies, [AtrBasedDynamicStopLossStrategy])

    def test_local_discovery_resolves_strategy(self):
        resolved = resolve_strategy(
            "atr_based_dynamic_stop_loss_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(resolved.strategy_cls, AtrBasedDynamicStopLossStrategy)
        self.assertIs(resolved.config_cls, AtrBasedDynamicStopLossStrategyConfig)

    def test_existing_position_or_reserved_order_blocks_another_entry(self) -> None:
        kwargs = dict(
            initial_capital=10000.0,
            leverage=1.0,
            order_fraction=1.0,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=10000.0,
        )
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(current_gross_exposure=1.0, reserved_open_order_exposure=0.0, **kwargs)
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(current_gross_exposure=0.0, reserved_open_order_exposure=1.0, **kwargs)

    def test_leverage_scales_target_notional(self) -> None:
        base = capital_fraction_decision(
            initial_capital=10000.0,
            leverage=1.0,
            order_fraction=1.0,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=2.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=10000.0,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
        )
        leveraged = capital_fraction_decision(
            initial_capital=10000.0,
            leverage=2.0,
            order_fraction=1.0,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=2.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=10000.0,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
        )
        self.assertEqual(base.target_notional, 10000.0)
        self.assertEqual(leveraged.target_notional, 20000.0)


if __name__ == "__main__":
    unittest.main()
