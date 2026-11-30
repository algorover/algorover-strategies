from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.dual_moving_average_reversal_strategy as package
from strategies.dual_moving_average_reversal_strategy.strategy import band_scalper_signals
from strategies.dual_moving_average_reversal_strategy.strategy import DualMovingAverageReversal
from strategies.dual_moving_average_reversal_strategy.strategy import DualMovingAverageReversalConfig
from strategies.dual_moving_average_reversal_strategy.strategy import next_ema


class DualMovingAverageReversalTests(unittest.TestCase):
    def test_config_uses_representable_fmz_defaults(self):
        config = DualMovingAverageReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )

        self.assertTrue(config.allow_long)
        self.assertTrue(config.allow_short)
        self.assertEqual(config.take_percent, 0.0)
        self.assertTrue(config.bands_entry)
        self.assertFalse(config.counter_trend_entry)
        self.assertTrue(config.double_body)
        self.assertEqual(config.period, 20)

    def test_body_ema_matches_source_recursive_formula(self):
        first = next_ema(None, 10.0, 30)
        second = next_ema(first, 20.0, 30)

        self.assertEqual(first, 10.0)
        self.assertAlmostEqual(second, 10.0 + 10.0 * 2.0 / 31.0)

    def test_with_trend_pullbacks_follow_source_direction(self):
        common = {
            "body": 1.0,
            "smoothed_body": 1.0,
            "close": 100.0,
            "high_band": 101.0,
            "low_band_2": 98.0,
            "average_entry_price": None,
            "take_percent": 0.0,
            "bands_entry": True,
            "double_body": True,
            "allow_long": True,
            "allow_short": True,
            "counter_trend_entry": False,
        }

        self.assertEqual(
            band_scalper_signals(
                trend=1,
                bar_direction=-1,
                previous_bar_direction=-1,
                **common,
            ),
            (True, False),
        )
        self.assertEqual(
            band_scalper_signals(
                trend=-1,
                bar_direction=1,
                previous_bar_direction=1,
                **common,
            ),
            (False, True),
        )

    def test_counter_trend_entry_requires_opt_in_and_take_threshold(self):
        inputs = {
            "trend": -1,
            "bar_direction": -1,
            "previous_bar_direction": 1,
            "body": 1.0,
            "smoothed_body": 1.0,
            "close": 94.0,
            "high_band": 102.0,
            "low_band_2": 95.0,
            "average_entry_price": 100.0,
            "take_percent": 5.0,
            "bands_entry": True,
            "double_body": True,
            "allow_long": True,
            "allow_short": True,
        }

        self.assertEqual(
            band_scalper_signals(counter_trend_entry=False, **inputs),
            (False, False),
        )
        self.assertEqual(
            band_scalper_signals(counter_trend_entry=True, **inputs),
            (True, False),
        )
        inputs["close"] = 95.0
        self.assertEqual(
            band_scalper_signals(counter_trend_entry=True, **inputs),
            (False, False),
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])

        config = DualMovingAverageReversalConfig(**values)

        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreater(config.warmup_days, 0)
        self.assertIsInstance(DualMovingAverageReversal(config), DualMovingAverageReversal)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [DualMovingAverageReversalConfig])
        self.assertEqual(strategies, [DualMovingAverageReversal])

    def test_local_discovery_resolves_package(self):
        descriptor = resolve_strategy("dual_moving_average_reversal_strategy", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, DualMovingAverageReversal)
        self.assertIs(descriptor.config_cls, DualMovingAverageReversalConfig)


if __name__ == "__main__":
    unittest.main()
