from __future__ import annotations

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.atr_ema_dynamic_stop as package
from strategies.atr_ema_dynamic_stop.strategy import AtrEmaDynamicStop
from strategies.atr_ema_dynamic_stop.strategy import AtrEmaDynamicStopConfig
from strategies.atr_ema_dynamic_stop.strategy import update_source_state


class AtrEmaDynamicStopTests(unittest.TestCase):
    def test_explicit_config_uses_representable_fmz_defaults(self):
        config = AtrEmaDynamicStopConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            key_value=1.0,
            atr_period=10,
            stop_loss_atr_multiple=2.0,
            initial_capital=100000,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
            warmup_days=1,
        )
        strategy = AtrEmaDynamicStop(config)

        self.assertEqual(config.key_value, 1.0)
        self.assertEqual(config.atr_period, 10)
        self.assertEqual(config.stop_loss_atr_multiple, 2.0)
        self.assertEqual(repr(strategy.atr), "AverageTrueRange(10, WILDER, True, 0.0)")

    def test_recursive_trailing_stop_and_buy_signal_match_source(self):
        first = update_source_state(
            source=100.0,
            atr=10.0,
            key_value=1.0,
            stop_loss_atr_multiple=2.0,
            previous=None,
        )
        crossed_down = update_source_state(
            source=80.0,
            atr=10.0,
            key_value=1.0,
            stop_loss_atr_multiple=2.0,
            previous=first,
        )
        crossed_up = update_source_state(
            source=105.0,
            atr=10.0,
            key_value=1.0,
            stop_loss_atr_multiple=2.0,
            previous=crossed_down,
        )

        self.assertEqual(first.trailing_stop, 90.0)
        self.assertTrue(crossed_down.sell)
        self.assertEqual(crossed_down.position_direction, -1)
        self.assertTrue(crossed_up.buy)
        self.assertEqual(crossed_up.position_direction, 1)

    def test_stop_level_preserves_source_global_max_behavior(self):
        first = update_source_state(
            source=100.0,
            atr=10.0,
            key_value=1.0,
            stop_loss_atr_multiple=2.0,
            previous=None,
        )
        second = update_source_state(
            source=95.0,
            atr=10.0,
            key_value=1.0,
            stop_loss_atr_multiple=2.0,
            previous=first,
        )

        self.assertEqual(first.stop_level, 110.0)
        self.assertEqual(second.stop_level, 110.0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = AtrEmaDynamicStopConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            key_value=strategy_data["key_value"],
            atr_period=strategy_data["atr_period"],
            stop_loss_atr_multiple=strategy_data["stop_loss_atr_multiple"],
            initial_capital=strategy_data["initial_capital"],
            leverage=strategy_data["leverage"],
            order_fraction=strategy_data["order_fraction"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
            warmup_days=strategy_data["warmup_days"],
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.atr_period, 0)
        self.assertGreater(config.warmup_days * 24, config.atr_period)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy_data["bar_type"])

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [AtrEmaDynamicStopConfig])
        self.assertEqual(strategies, [AtrEmaDynamicStop])

    def test_local_discovery_resolves_strategy(self):
        resolved = resolve_strategy("atr_ema_dynamic_stop", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(resolved.strategy_cls, AtrEmaDynamicStop)
        self.assertIs(resolved.config_cls, AtrEmaDynamicStopConfig)



class ExposureSizingTest(unittest.TestCase):
    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=70001.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=70001.0,
            )

if __name__ == "__main__":
    unittest.main()
