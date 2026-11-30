from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.dynamic_trend_tracking_reversal as package
from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_trend_tracking_reversal.strategy import (
    DynamicTrendTrackingReversal,
)
from strategies.dynamic_trend_tracking_reversal.strategy import (
    DynamicTrendTrackingReversalConfig,
)
from strategies.dynamic_trend_tracking_reversal.strategy import SequentialState


class DynamicTrendTrackingReversalTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_defaults(self):
        config = DynamicTrendTrackingReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            include_sr_crosses=True,
            show_count_1_to_4=True,
            trade_size=1,
            warmup_days=1,
        )

        self.assertTrue(config.include_sr_crosses)
        self.assertTrue(config.show_count_1_to_4)
        self.assertEqual(config.trade_size, 1)
        self.assertEqual(config.warmup_days, 1)

    def test_seven_down_counts_enter_long_and_reset_after_completion(self):
        state = SequentialState()
        bars = [(110.0, 100.0), (109.0, 99.0)]
        bars.extend((108.0 - index, 98.0 - index) for index in range(7))

        signals = [
            state.update(high=high, low=low, close=low + 2.0, include_sr_crosses=True)
            for high, low in bars
        ]

        self.assertEqual([signal.count for signal in signals[2:]], list(range(1, 8)))
        self.assertTrue(signals[-1].long_entry)
        self.assertFalse(signals[-1].short_entry)
        reset = state.update(high=99.0, low=89.0, close=91.0, include_sr_crosses=True)
        self.assertEqual(reset.count, 1)

    def test_seven_up_counts_enter_short(self):
        state = SequentialState()
        bars = [(100.0, 90.0), (101.0, 91.0)]
        bars.extend((102.0 + index, 92.0 + index) for index in range(7))

        signal = None
        for high, low in bars:
            signal = state.update(
                high=high,
                low=low,
                close=high - 2.0,
                include_sr_crosses=True,
            )

        assert signal is not None
        self.assertTrue(signal.short_entry)
        self.assertTrue(signal.long_exit)
        self.assertFalse(signal.long_entry)

    def test_five_count_reversals_exit_the_matching_position(self):
        upward = SequentialState()
        downward = SequentialState()
        up_signal = down_signal = None
        for index in range(7):
            up_signal = upward.update(
                high=100.0 + index,
                low=90.0 + index,
                close=95.0 + index,
                include_sr_crosses=False,
            )
            down_signal = downward.update(
                high=110.0 - index,
                low=100.0 - index,
                close=105.0 - index,
                include_sr_crosses=False,
            )

        assert up_signal is not None and down_signal is not None
        self.assertEqual(up_signal.count, 5)
        self.assertTrue(up_signal.long_exit)
        self.assertEqual(down_signal.count, 5)
        self.assertTrue(down_signal.short_exit)

    def test_support_cross_exit_respects_toggle(self):
        enabled = SequentialState()
        disabled = SequentialState()
        bars = [(110.0, 100.0), (109.0, 99.0)]
        bars.extend((108.0 - index, 98.0 - index) for index in range(7))
        for high, low in bars:
            enabled.update(high=high, low=low, close=high, include_sr_crosses=True)
            disabled.update(high=high, low=low, close=high, include_sr_crosses=False)

        enabled_signal = enabled.update(
            high=120.0,
            low=80.0,
            close=80.0,
            include_sr_crosses=True,
        )
        disabled_signal = disabled.update(
            high=120.0,
            low=80.0,
            close=80.0,
            include_sr_crosses=False,
        )

        self.assertTrue(enabled_signal.long_exit)
        self.assertFalse(disabled_signal.long_exit)

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = DynamicTrendTrackingReversalConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            include_sr_crosses=strategy_data["include_sr_crosses"],
            show_count_1_to_4=strategy_data["show_count_1_to_4"],
            trade_size=strategy_data["trade_size"],
            warmup_days=strategy_data["warmup_days"],
        )

        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.trade_size, 0)
        self.assertGreater(config.warmup_days, 0)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [DynamicTrendTrackingReversalConfig])
        self.assertEqual(strategies, [DynamicTrendTrackingReversal])

    def test_local_discovery_resolves_strategy(self):
        resolved = resolve_strategy("dynamic_trend_tracking_reversal", strategies_root=Path(__file__).resolve().parents[2])

        self.assertEqual(resolved.strategy_cls, DynamicTrendTrackingReversal)
        self.assertEqual(resolved.config_cls, DynamicTrendTrackingReversalConfig)


if __name__ == "__main__":
    unittest.main()
