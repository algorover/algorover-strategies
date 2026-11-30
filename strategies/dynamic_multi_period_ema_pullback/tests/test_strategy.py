from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_multi_period_ema_pullback.strategy import DynamicMultiPeriodEmaPullback
from strategies.dynamic_multi_period_ema_pullback.strategy import DynamicMultiPeriodEmaPullbackConfig
from strategies.dynamic_multi_period_ema_pullback.strategy import evaluate_signals


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def make_config(**overrides) -> DynamicMultiPeriodEmaPullbackConfig:
    """Build an explicit config without relying on the mutable recommended preset."""
    values = {"instrument_id": INSTRUMENT, "bar_type": BAR_TYPE}
    values.update(overrides)
    return DynamicMultiPeriodEmaPullbackConfig(**values)


class DynamicMultiPeriodEmaPullbackTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_numeric_defaults(self) -> None:
        config = make_config()
        self.assertEqual(
            (
                config.ema5_period,
                config.ema8_period,
                config.ema13_period,
                config.ema21_period,
                config.ema50_period,
                config.full_position_qty,
            ),
            (5, 8, 13, 21, 50, 100.0),
        )

    def test_entry_crosses_and_pullback_match_source_rules(self) -> None:
        signals = evaluate_signals(
            previous_close=99.0,
            close=102.0,
            low=98.0,
            previous_emas=(99.0, 100.0, 101.0, 102.0, 100.0),
            current_emas=(103.0, 102.0, 102.0, 101.0, 101.0),
        )
        self.assertTrue(signals["step1"])
        self.assertTrue(signals["step2"])
        self.assertTrue(signals["step3"])
        self.assertTrue(signals["pullback"])
        self.assertTrue(signals["above_ema50"])

    def test_exit_crosses_and_all_below_match_source_rules(self) -> None:
        signals = evaluate_signals(
            previous_close=90.0,
            close=89.0,
            low=88.0,
            previous_emas=(105.0, 104.0, 103.0, 102.0, 100.0),
            current_emas=(95.0, 94.0, 96.0, 95.0, 100.0),
        )
        self.assertTrue(signals["half_close"])
        self.assertTrue(signals["full_close"])
        self.assertTrue(signals["all_below"])

    def test_warmup_must_cover_longest_ema(self) -> None:
        with self.assertRaisesRegex(ValueError, "warmup_days"):
            DynamicMultiPeriodEmaPullback(make_config(warmup_days=49))

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).resolve().parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = DynamicMultiPeriodEmaPullbackConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            ema5_period=strategy_values["ema5_period"],
            ema8_period=strategy_values["ema8_period"],
            ema13_period=strategy_values["ema13_period"],
            ema21_period=strategy_values["ema21_period"],
            ema50_period=strategy_values["ema50_period"],
            full_position_qty=strategy_values["full_position_qty"],
            warmup_days=strategy_values["warmup_days"],
        )
        DynamicMultiPeriodEmaPullback(config)
        self.assertEqual(str(config.instrument_id), str(config.bar_type.instrument_id))
        self.assertEqual(
            preset["backtest"]["markets"][0]["bar_type"],
            strategy_values["bar_type"],
        )

    def test_strategy_is_discoverable(self) -> None:
        descriptor = resolve_strategy("dynamic_multi_period_ema_pullback", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIsNotNone(descriptor)


if __name__ == "__main__":
    unittest.main()
