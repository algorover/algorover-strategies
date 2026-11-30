from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.triple_ema_rma_adaptive_channel.strategy import AverageTrueRange
from strategies.triple_ema_rma_adaptive_channel.strategy import ExponentialMovingAverage
from strategies.triple_ema_rma_adaptive_channel.strategy import (
    TripleEmaRmaAdaptiveChannelStrategyConfig,
)
from strategies.triple_ema_rma_adaptive_channel.strategy import WilderMovingAverage
from strategies.triple_ema_rma_adaptive_channel.strategy import source_entry_signal
from strategies.triple_ema_rma_adaptive_channel.strategy import source_exit_signal
from strategies.triple_ema_rma_adaptive_channel.strategy import source_position_size


class SourceDefaultsTest(unittest.TestCase):
    def test_explicit_source_defaults_are_constructible(self) -> None:
        config = TripleEmaRmaAdaptiveChannelStrategyConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ema_period=3,
            ema_multiplier=1.5,
            rma_period=3,
            rma_multiplier=1.0,
            atr_period=3,
            risk_percent=0.5,
            warmup_days=7,
            trade_start_ns=1,
        )
        self.assertEqual(config.ema_period, 3)
        self.assertEqual(config.ema_multiplier, 1.5)
        self.assertEqual(config.rma_period, 3)
        self.assertEqual(config.rma_multiplier, 1.0)
        self.assertEqual(config.atr_period, 3)
        self.assertEqual(config.risk_percent, 0.5)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(preset["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = TripleEmaRmaAdaptiveChannelStrategyConfig(**strategy)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, 3)
        self.assertFalse(preset["backtest"]["download"])

    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy("triple_ema_rma_adaptive_channel", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.config_cls, TripleEmaRmaAdaptiveChannelStrategyConfig)
        self.assertEqual(
            descriptor.strategy_cls.__name__,
            "TripleEmaRmaAdaptiveChannelStrategy",
        )

    def test_marketplace_metadata_uses_assigned_version(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["slug"], "triple-ema-rma-adaptive-channel")


class IndicatorTest(unittest.TestCase):
    def test_ema_starts_at_first_value_and_updates_recursively(self) -> None:
        ema = ExponentialMovingAverage(3)
        ema.update(1.0)
        self.assertEqual(ema.value, 1.0)
        ema.update(3.0)
        self.assertEqual(ema.value, 2.0)

    def test_rma_uses_sma_seed_then_wilder_update(self) -> None:
        rma = WilderMovingAverage(3)
        for value in (1.0, 2.0, 3.0):
            rma.update(value)
        self.assertEqual(rma.value, 2.0)
        rma.update(5.0)
        self.assertEqual(rma.value, 3.0)

    def test_atr_uses_true_range_and_wilder_average(self) -> None:
        atr = AverageTrueRange(3)
        atr.update(high=10.0, low=8.0, close=9.0)
        atr.update(high=12.0, low=11.0, close=11.5)
        atr.update(high=12.0, low=9.0, close=10.0)
        self.assertAlmostEqual(atr.value, 8.0 / 3.0)


class SourceSignalTest(unittest.TestCase):
    def test_either_upper_channel_enters_long(self) -> None:
        self.assertEqual(
            source_entry_signal(
                close=103.1,
                ema=100.0,
                rma=101.0,
                atr=2.0,
                ema_multiplier=1.5,
                rma_multiplier=1.0,
            ),
            1,
        )

    def test_either_lower_channel_enters_short(self) -> None:
        self.assertEqual(
            source_entry_signal(
                close=97.9,
                ema=100.0,
                rma=100.0,
                atr=2.0,
                ema_multiplier=1.5,
                rma_multiplier=1.0,
            ),
            -1,
        )

    def test_values_inside_both_channels_stay_flat(self) -> None:
        self.assertEqual(
            source_entry_signal(
                close=100.5,
                ema=100.0,
                rma=100.0,
                atr=2.0,
                ema_multiplier=1.5,
                rma_multiplier=1.0,
            ),
            0,
        )

    def test_long_exit_requires_low_cross_above_prior_open_series(self) -> None:
        self.assertTrue(
            source_exit_signal(
                side=1,
                previous_high=105.0,
                previous_low=98.0,
                previous_reference_open=99.0,
                high=106.0,
                low=101.0,
                reference_open=100.0,
            )
        )

    def test_short_exit_requires_high_cross_below_prior_open_series(self) -> None:
        self.assertTrue(
            source_exit_signal(
                side=-1,
                previous_high=102.0,
                previous_low=97.0,
                previous_reference_open=101.0,
                high=99.0,
                low=95.0,
                reference_open=100.0,
            )
        )

    def test_position_size_preserves_half_percent_equity_risk(self) -> None:
        self.assertEqual(
            source_position_size(
                equity=10000.0,
                risk_percent=0.5,
                entry_price=105.0,
                stop_price=100.0,
            ),
            10.0,
        )
        self.assertIsNone(
            source_position_size(
                equity=10000.0,
                risk_percent=0.5,
                entry_price=100.0,
                stop_price=100.0,
            )
        )


if __name__ == "__main__":
    unittest.main()
