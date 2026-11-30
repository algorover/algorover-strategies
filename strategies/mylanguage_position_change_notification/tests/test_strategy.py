from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.mylanguage_position_change_notification.strategy import (
    MyLanguagePositionChangeNotificationConfig,
)
from strategies.mylanguage_position_change_notification.strategy import (
    channel_reversal_signal,
)


PACKAGE_DIR = Path(__file__).resolve().parents[1]


class ChannelReversalSignalTest(unittest.TestCase):
    def test_fmz_defaults_target_short_above_ten_bar_high(self) -> None:
        signal = channel_reversal_signal(
            close=11.0,
            prior_highs=[float(value) for value in range(1, 11)],
            prior_lows=[float(value) for value in range(1, 16)],
            high_period=10,
            low_period=15,
        )

        self.assertEqual(signal, OrderSide.SELL)

    def test_fmz_defaults_target_long_below_fifteen_bar_low(self) -> None:
        signal = channel_reversal_signal(
            close=0.5,
            prior_highs=[float(value) for value in range(1, 11)],
            prior_lows=[float(value) for value in range(1, 16)],
            high_period=10,
            low_period=15,
        )

        self.assertEqual(signal, OrderSide.BUY)

    def test_signal_waits_for_both_source_windows(self) -> None:
        signal = channel_reversal_signal(
            close=100.0,
            prior_highs=[1.0] * 10,
            prior_lows=[1.0] * 14,
            high_period=10,
            low_period=15,
        )

        self.assertIsNone(signal)


class RecommendedPresetTest(unittest.TestCase):
    def test_default_preset_is_loadable_and_consistent(self) -> None:
        preset = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text())
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]

        config = MyLanguagePositionChangeNotificationConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            high_period=strategy["high_period"],
            low_period=strategy["low_period"],
            order_fraction=strategy["order_fraction"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
            warmup_days=strategy["warmup_days"],
        )

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, max(config.high_period, config.low_period))


if __name__ == "__main__":
    unittest.main()
