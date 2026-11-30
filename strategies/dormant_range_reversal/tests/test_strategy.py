from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.dormant_range_reversal import DormantRangeReversal
from strategies.dormant_range_reversal import DormantRangeReversalConfig
from strategies.dormant_range_reversal.strategy import adjust_fixed_ratio_cash
from strategies.dormant_range_reversal.strategy import dormant_range_levels


class DormantRangeSignalTest(unittest.TestCase):
    def test_source_defaults_build_expected_levels(self) -> None:
        config = DormantRangeReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            nr_length=4,
            stop_loss_factor=0.5,
            fixed_ratio=400.0,
            increasing_order_amount=200.0,
            cash_fraction=0.95,
            warmup_days=5,
        )
        levels = dormant_range_levels(
            highs=[110.0, 108.0, 107.0, 106.0, 105.0],
            lows=[90.0, 91.0, 92.0, 93.0, 95.0],
            nr_length=config.nr_length,
            stop_loss_factor=config.stop_loss_factor,
        )
        self.assertIsNotNone(levels)
        assert levels is not None
        self.assertEqual(levels.long_entry, 110.0)
        self.assertEqual(levels.long_stop, 100.0)
        self.assertEqual(levels.long_target, 130.0)
        self.assertEqual(levels.short_entry, 90.0)
        self.assertEqual(levels.short_stop, 100.0)
        self.assertEqual(levels.short_target, 70.0)

    def test_configurable_condition_retains_source_four_bar_reference(self) -> None:
        levels = dormant_range_levels(
            highs=[120.0, 115.0, 112.0, 110.0, 111.0, 109.0, 108.0],
            lows=[80.0, 85.0, 88.0, 90.0, 89.0, 91.0, 92.0],
            nr_length=6,
            stop_loss_factor=1.0,
        )
        self.assertIsNotNone(levels)
        assert levels is not None
        self.assertEqual(levels.long_entry, 112.0)
        self.assertEqual(levels.short_entry, 88.0)

    def test_non_dormant_bar_has_no_levels(self) -> None:
        self.assertIsNone(
            dormant_range_levels(
                highs=[110.0, 108.0, 107.0, 106.0, 111.0],
                lows=[90.0, 91.0, 92.0, 93.0, 89.0],
                nr_length=4,
                stop_loss_factor=0.5,
            ),
        )

    def test_fixed_ratio_adjusts_only_for_complete_crossed_bands(self) -> None:
        self.assertEqual(adjust_fixed_ratio_cash(50850, 50000, 47500, 400, 200), (50800, 47900))
        self.assertEqual(adjust_fixed_ratio_cash(49150, 50000, 47500, 400, 200), (49200, 47100))
        self.assertEqual(adjust_fixed_ratio_cash(50400, 50000, 47500, 400, 200), (50000, 47500))


class DormantRangePackageTest(unittest.TestCase):
    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertGreaterEqual(strategy["warmup_days"], max(strategy["nr_length"], 4) + 1)
        DormantRangeReversalConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            nr_length=strategy["nr_length"],
            stop_loss_factor=strategy["stop_loss_factor"],
            fixed_ratio=strategy["fixed_ratio"],
            increasing_order_amount=strategy["increasing_order_amount"],
            cash_fraction=strategy["cash_fraction"],
            warmup_days=strategy["warmup_days"],
        )

    def test_discovery_resolves_exact_concrete_exports(self) -> None:
        descriptor = resolve_strategy("dormant_range_reversal", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, DormantRangeReversal)
        self.assertIs(descriptor.config_cls, DormantRangeReversalConfig)


if __name__ == "__main__":
    unittest.main()
