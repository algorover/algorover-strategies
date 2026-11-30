from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_channel_tracking_reversal_strategy.strategy import DualChannelState
from strategies.dual_channel_tracking_reversal_strategy.strategy import (
    DualChannelTrackingReversal,
)
from strategies.dual_channel_tracking_reversal_strategy.strategy import (
    DualChannelTrackingReversalConfig,
)
from strategies.dual_channel_tracking_reversal_strategy.strategy import exit_levels
from strategies.dual_channel_tracking_reversal_strategy.strategy import exit_triggered
from strategies.dual_channel_tracking_reversal_strategy.strategy import signal_direction


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
STRATEGY_ROOT = Path(__file__).resolve().parents[1]


class SourceContractTests(unittest.TestCase):
    def test_explicit_fmz_defaults(self) -> None:
        config = DualChannelTrackingReversalConfig(
            instrument_id=INSTRUMENT,
            bar_type=BAR_TYPE,
            bb_length=20,
            bb_multiplier=2.0,
            kc_length=22,
            kc_multiplier=1.5,
            use_true_range=True,
            roc_length=30,
            percent_change=7.0,
            stop_loss_percent=100.0,
            take_profit_percent=5000.0,
            warmup_days=3,
        )
        self.assertEqual(config.bb_length, 20)
        self.assertEqual(config.kc_length, 22)
        self.assertEqual(config.roc_length, 30)
        self.assertEqual(config.stop_loss_percent, 100.0)
        self.assertEqual(config.take_profit_percent, 5000.0)
        self.assertIsInstance(DualChannelTrackingReversal(config), DualChannelTrackingReversal)

    def test_signal_uses_absolute_roc_gate_and_regression_sign(self) -> None:
        self.assertEqual(
            signal_direction(regression_value=1.0, ema_roc=-4.0, percent_change=7.0),
            "LONG",
        )
        self.assertEqual(
            signal_direction(regression_value=-1.0, ema_roc=4.0, percent_change=7.0),
            "SHORT",
        )
        self.assertIsNone(
            signal_direction(regression_value=1.0, ema_roc=3.5, percent_change=7.0),
        )

    def test_default_exit_levels_preserve_source_arithmetic(self) -> None:
        self.assertEqual(
            exit_levels(
                direction="LONG",
                entry_price=100.0,
                stop_loss_percent=100.0,
                take_profit_percent=5000.0,
            ),
            (0.0, 5100.0),
        )
        self.assertEqual(
            exit_levels(
                direction="SHORT",
                entry_price=100.0,
                stop_loss_percent=100.0,
                take_profit_percent=5000.0,
            ),
            (200.0, -4900.0),
        )
        self.assertTrue(
            exit_triggered(
                direction="LONG",
                bar_high=111.0,
                bar_low=99.0,
                stop_price=90.0,
                take_price=110.0,
            ),
        )

    def test_state_warms_up_and_deduplicates_completed_bars(self) -> None:
        state = DualChannelState(
            bb_length=3,
            bb_multiplier=2.0,
            kc_length=3,
            kc_multiplier=1.5,
            use_true_range=True,
            roc_length=4,
            percent_change=1.0,
        )
        for index in range(1, 8):
            close = 100.0 + index * index
            self.assertTrue(
                state.update(high=close + 1.0, low=close - 1.0, close=close, bar_key=index),
            )
        self.assertTrue(state.ready)
        self.assertFalse(
            state.update(high=150.0, low=149.0, close=149.5, bar_key=7),
        )
        self.assertIsNotNone(state.squeeze_on)


class PackageContractTests(unittest.TestCase):
    def test_default_preset_is_loadable_and_consistent(self) -> None:
        preset = json.loads(
            (STRATEGY_ROOT / "configs" / "default.json").read_text(encoding="utf-8"),
        )
        strategy = preset["strategy"]
        config_values = dict(strategy)
        config_values["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        config_values["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = DualChannelTrackingReversalConfig(**config_values)
        self.assertIsInstance(DualChannelTrackingReversal(config), DualChannelTrackingReversal)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreaterEqual(config.warmup_days * 24, config.kc_length * 2 - 1)

    def test_marketplace_version_and_discovery(self) -> None:
        manifest = json.loads(
            (STRATEGY_ROOT / "marketplace.json").read_text(encoding="utf-8"),
        )
        self.assertRegex(manifest["version"], r"^\d+\.\d+\.\d+$")
        descriptor = resolve_strategy(
            "dual_channel_tracking_reversal_strategy", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualChannelTrackingReversal)
        self.assertIs(descriptor.config_cls, DualChannelTrackingReversalConfig)


if __name__ == "__main__":
    unittest.main()
