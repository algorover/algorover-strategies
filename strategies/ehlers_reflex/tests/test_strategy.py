"""Public signal and optimized-default behavior for Ehlers Reflex."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ehlers_reflex.strategy import EhlersReflexConfig, reflex_direction


class ReflexDirectionTests(unittest.TestCase):
    def test_zero_cross_requires_matching_ema_regime(self) -> None:
        cases = (
            ((-0.2, 0.1, 101.0, 100.0), "LONG"),
            ((0.2, -0.1, 99.0, 100.0), "SHORT"),
            ((-0.2, 0.1, 99.0, 100.0), None),
            ((0.2, -0.1, 101.0, 100.0), None),
        )
        for arguments, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(reflex_direction(*arguments), expected)

    def test_defaults_match_the_sharpe_optimized_platform_run(self) -> None:
        config = EhlersReflexConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.reflex_period, 24)
        self.assertEqual(config.ema_period, 200)
        self.assertEqual(config.atr_period, 14)
        self.assertEqual(config.atr_stop_multiple, 1.5)
        self.assertEqual(config.order_fraction, 0.8)
        self.assertEqual(config.max_hold_bars, 144)

    def test_default_preset_locks_platform_backtest_contract(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        self.assertEqual(preset["strategy"]["reflex_period"], 24)
        self.assertEqual(preset["strategy"]["max_hold_bars"], 144)
        self.assertEqual(preset["backtest"]["days"], 92)
        self.assertFalse(preset["backtest"]["download"])
        self.assertTrue(preset["backtest"]["export_artifacts"])
        venue = preset["backtest"]["venues"]["BINANCE"]
        self.assertEqual(venue["starting_balance"], 10_000)
        self.assertEqual(venue["maker_fee_bps"], 7.0)
        self.assertEqual(venue["taker_fee_bps"], 7.0)

    def test_manifest_v2_binds_one_complete_benchmark(self) -> None:
        strategy_dir = Path(__file__).parents[1]
        manifest = json.loads((strategy_dir / "marketplace.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["manifest_version"], 2)
        self.assertEqual(set(manifest["translations"]), {"ko", "zh-CN", "zh-TW"})
        for translation in manifest["translations"].values():
            self.assertEqual(set(translation), {"name", "summary", "description"})
        self.assertEqual(manifest["benchmark"]["preset"], "default")

if __name__ == "__main__":
    unittest.main()
