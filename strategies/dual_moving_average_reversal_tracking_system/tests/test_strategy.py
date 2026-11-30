from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_moving_average_reversal_tracking_system.strategy import (
    DualMovingAverageReversalTrackingStrategyConfig,
)
from strategies.dual_moving_average_reversal_tracking_system.strategy import consensus_signal
from strategies.dual_moving_average_reversal_tracking_system.strategy import (
    ichimoku_next_state,
)
from strategies.dual_moving_average_reversal_tracking_system.strategy import (
    reversal_next_state,
)


class SignalTests(unittest.TestCase):
    def test_reversal_long_condition_matches_source(self) -> None:
        self.assertEqual(
            reversal_next_state(
                close_two_bars_ago=99.0,
                previous_close=100.0,
                close=101.0,
                fast=60.0,
                slow=65.0,
                level=50.0,
                previous_state=-1,
            ),
            1,
        )

    def test_reversal_short_condition_matches_source(self) -> None:
        self.assertEqual(
            reversal_next_state(
                close_two_bars_ago=101.0,
                previous_close=100.0,
                close=99.0,
                fast=40.0,
                slow=35.0,
                level=50.0,
                previous_state=1,
            ),
            -1,
        )

    def test_reversal_state_persists_without_a_trigger(self) -> None:
        self.assertEqual(
            reversal_next_state(
                close_two_bars_ago=100.0,
                previous_close=100.0,
                close=100.0,
                fast=50.0,
                slow=50.0,
                level=50.0,
                previous_state=-1,
            ),
            -1,
        )

    def test_ichimoku_short_condition_has_precedence(self) -> None:
        self.assertEqual(
            ichimoku_next_state(
                close=90.0,
                displaced_span_a=100.0,
                span_b=80.0,
                previous_state=1,
            ),
            -1,
        )

    def test_consensus_flattens_disagreement_and_supports_source_reverse(self) -> None:
        self.assertEqual(consensus_signal(1, -1, False), 0)
        self.assertEqual(consensus_signal(1, 1, False), 1)
        self.assertEqual(consensus_signal(1, 1, True), -1)


class ConfigurationTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_source_defaults(self) -> None:
        config = DualMovingAverageReversalTrackingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            conversion_period=9,
            base_period=26,
            lagging_span_2_period=52,
            displacement=26,
            trade_reverse=False,
        )
        self.assertEqual(config.length, 14)
        self.assertEqual(config.k_smoothing, 1)
        self.assertEqual(config.d_length, 3)
        self.assertEqual(config.level, 50.0)
        self.assertEqual(config.conversion_period, 9)
        self.assertEqual(config.base_period, 26)
        self.assertEqual(config.lagging_span_2_period, 52)
        self.assertEqual(config.displacement, 26)
        self.assertFalse(config.trade_reverse)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        config = DualMovingAverageReversalTrackingStrategyConfig(**preset["strategy"])
        market = preset["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        required_bars = config.lagging_span_2_period + config.displacement
        self.assertGreaterEqual(config.warmup_days * 24, required_bars)


if __name__ == "__main__":
    unittest.main()
