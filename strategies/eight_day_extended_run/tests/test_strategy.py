from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.eight_day_extended_run import EightDayExtendedRunStrategy
from strategies.eight_day_extended_run import EightDayExtendedRunStrategyConfig
from strategies.eight_day_extended_run.strategy import ExtendedRunSignal


class EightDayExtendedRunRulesTest(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = EightDayExtendedRunStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            sma_period=5,
            extended_run_bars=8,
            hold_bars=10,
        )
        self.assertEqual(config.sma_period, 5)
        self.assertEqual(config.extended_run_bars, 8)
        self.assertEqual(config.hold_bars, 10)

    def test_long_signal_uses_previous_extended_run_and_current_pullback(self) -> None:
        signal = ExtendedRunSignal(sma_period=2, extended_run_bars=2, hold_bars=2)
        decisions = [signal.update(close) for close in (10.0, 10.0, 8.0, 12.0, 12.0, 12.0, 10.0)]
        self.assertTrue(all(item.entry_side is None for item in decisions[:-1]))
        self.assertEqual(decisions[-1].entry_side, "LONG")

    def test_short_signal_preserves_source_direction(self) -> None:
        signal = ExtendedRunSignal(sma_period=2, extended_run_bars=2, hold_bars=2)
        decisions = [signal.update(close) for close in (10.0, 10.0, 12.0, 8.0, 8.0, 8.0, 10.0)]
        self.assertTrue(all(item.entry_side is None for item in decisions[:-1]))
        self.assertEqual(decisions[-1].entry_side, "SHORT")

    def test_timed_exit_occurs_only_after_more_than_hold_bars(self) -> None:
        signal = ExtendedRunSignal(sma_period=2, extended_run_bars=2, hold_bars=2)
        for close in (10.0, 10.0, 8.0, 12.0, 12.0, 12.0):
            signal.update(close)
        entry = signal.update(10.0)
        first = signal.update(10.0)
        second = signal.update(10.0)
        third = signal.update(10.0)
        self.assertEqual(entry.entry_side, "LONG")
        self.assertFalse(first.exit_long)
        self.assertFalse(second.exit_long)
        self.assertTrue(third.exit_long)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = EightDayExtendedRunStrategyConfig(**strategy)
        self.assertEqual(str(config.instrument_id), strategy["instrument_id"])
        self.assertEqual(str(config.bar_type), strategy["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.sma_period + config.extended_run_bars)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy["bar_type"])

    def test_package_exports_exact_strategy_classes(self) -> None:
        from strategies import eight_day_extended_run as package

        exported = {name: getattr(package, name) for name in package.__all__}
        self.assertEqual(
            exported,
            {
                "EightDayExtendedRunStrategy": EightDayExtendedRunStrategy,
                "EightDayExtendedRunStrategyConfig": EightDayExtendedRunStrategyConfig,
            },
        )

    def test_local_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy(
            "eight_day_extended_run", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIsNotNone(descriptor)


if __name__ == "__main__":
    unittest.main()
