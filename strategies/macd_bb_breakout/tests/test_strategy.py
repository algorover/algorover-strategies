from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_bb_breakout as strategy_package
from strategies.macd_bb_breakout.strategy import MacdBbBreakoutConfig
from strategies.macd_bb_breakout.strategy import breakout_action
from strategies.macd_bb_breakout.strategy import population_bands


class SignalRulesTest(unittest.TestCase):
    def test_population_bands_match_source_calculation(self) -> None:
        upper, lower = population_bands([1.0, 2.0, 3.0], 1.0)
        self.assertAlmostEqual(upper, 2.816496580927726)
        self.assertAlmostEqual(lower, 1.183503419072274)

    def test_breakouts_enter_from_flat(self) -> None:
        self.assertEqual(breakout_action(2.1, 2.0, 1.0, "FLAT"), "ENTER_LONG")
        self.assertEqual(breakout_action(0.9, 2.0, 1.0, "FLAT"), "ENTER_SHORT")

    def test_opposite_breakouts_reverse_existing_positions(self) -> None:
        self.assertEqual(breakout_action(2.1, 2.0, 1.0, "SHORT"), "REVERSE_LONG")
        self.assertEqual(breakout_action(0.9, 2.0, 1.0, "LONG"), "REVERSE_SHORT")

    def test_same_side_and_band_equality_do_not_trade(self) -> None:
        self.assertIsNone(breakout_action(2.1, 2.0, 1.0, "LONG"))
        self.assertIsNone(breakout_action(0.9, 2.0, 1.0, "SHORT"))
        self.assertIsNone(breakout_action(2.0, 2.0, 1.0, "FLAT"))
        self.assertIsNone(breakout_action(1.0, 2.0, 1.0, "FLAT"))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdBbBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            take_profit_percent=1.0,
            stop_loss_percent=1.0,
            bb_period=10,
            deviations=1.0,
            fast_length=12,
            slow_length=26,
            signal_length=9,
            warmup_days=2,
        )
        self.assertEqual(
            (
                config.take_profit_percent,
                config.stop_loss_percent,
                config.bb_period,
                config.deviations,
                config.fast_length,
                config.slow_length,
                config.signal_length,
            ),
            (1.0, 1.0, 10, 1.0, 12, 26, 9),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdBbBreakoutConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_length + config.bb_period)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "macd_bb_breakout",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "MacdBbBreakout")
        self.assertEqual(descriptor.config_cls.__name__, "MacdBbBreakoutConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(strategy_package.__all__, ["MacdBbBreakout", "MacdBbBreakoutConfig"])

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "macd-bb-breakout")
        self.assertTrue(payload["version"])


if __name__ == "__main__":
    unittest.main()
