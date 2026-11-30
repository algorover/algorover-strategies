from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import cdc_action_zone_atr as strategy_package
from strategies.cdc_action_zone_atr.strategy import CdcActionZoneAtrConfig
from strategies.cdc_action_zone_atr.strategy import _AverageTrueRange
from strategies.cdc_action_zone_atr.strategy import fmz_entry_signal
from strategies.cdc_action_zone_atr.strategy import fmz_exit_levels
from strategies.cdc_action_zone_atr.strategy import fmz_exit_signal
from strategies.cdc_action_zone_atr.strategy import trend_state


class SignalRulesTest(unittest.TestCase):
    def test_ema_color_transitions_enter_in_both_directions(self) -> None:
        self.assertEqual(trend_state(11.0, 10.0), "LONG")
        self.assertEqual(trend_state(9.0, 10.0), "SHORT")
        self.assertEqual(trend_state(10.0, 10.0), "NEUTRAL")
        self.assertEqual(fmz_entry_signal("SHORT", "LONG"), "ENTER_LONG")
        self.assertEqual(fmz_entry_signal("LONG", "SHORT"), "ENTER_SHORT")
        self.assertIsNone(fmz_entry_signal("LONG", "LONG"))

    def test_exit_levels_use_current_atr_and_ten_previous_highs(self) -> None:
        previous_highs = tuple(float(value) for value in range(101, 112))
        trailing, take_profit, stop_loss = fmz_exit_levels(
            close=100.0,
            previous_highs=previous_highs,
            atr=2.0,
            atr_multiplier=2.5,
            take_profit_percent=10.0,
            stop_loss_percent=5.0,
        )
        self.assertEqual(trailing, 106.0)
        self.assertEqual(take_profit, 99.4)
        self.assertEqual(stop_loss, 5.0)

    def test_literal_source_exit_comparisons_are_preserved(self) -> None:
        self.assertEqual(fmz_exit_signal("LONG", 100.0, 99.4, 5.0), "EXIT_TAKE_PROFIT")
        self.assertEqual(fmz_exit_signal("SHORT", 100.0, 101.0, 5.0), "EXIT_TAKE_PROFIT")
        self.assertEqual(fmz_exit_signal("SHORT", 100.0, 99.4, 5.0), "EXIT_STOP_LOSS")
        self.assertIsNone(fmz_exit_signal("FLAT", 100.0, 99.4, 5.0))

    def test_atr_uses_wilder_smoothing_after_full_seed(self) -> None:
        indicator = _AverageTrueRange(3)
        indicator.update_raw(11.0, 9.0, 10.0)
        indicator.update_raw(13.0, 10.0, 12.0)
        indicator.update_raw(15.0, 11.0, 14.0)
        self.assertTrue(indicator.initialized)
        self.assertEqual(indicator.value, 3.0)
        indicator.update_raw(16.0, 14.0, 15.0)
        self.assertEqual(indicator.value, 8.0 / 3.0)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = CdcActionZoneAtrConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_ema_length=12,
            slow_ema_length=26,
            atr_length=14,
            atr_multiplier=2.5,
            take_profit_percent=10.0,
            stop_loss_percent=5.0,
            order_quantity=1.0,
            warmup_days=2,
        )
        self.assertEqual((config.fast_ema_length, config.slow_ema_length), (12, 26))
        self.assertEqual(config.atr_length, 14)
        self.assertEqual(config.atr_multiplier, 2.5)
        self.assertEqual((config.take_profit_percent, config.stop_loss_percent), (10.0, 5.0))

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = CdcActionZoneAtrConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_ema_length, config.slow_ema_length)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_ema_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("cdc_action_zone_atr", strategies_root=Path(__file__).parents[2])
        self.assertEqual(descriptor.strategy_cls.__name__, "CdcActionZoneAtr")
        self.assertEqual(descriptor.config_cls.__name__, "CdcActionZoneAtrConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(strategy_package.__all__, ["CdcActionZoneAtr", "CdcActionZoneAtrConfig"])

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "cdc-action-zone-atr")


if __name__ == "__main__":
    unittest.main()
