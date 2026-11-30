from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.cci_strong_breakthrough as strategy_package
from strategies.cci_strong_breakthrough.strategy import CciStrongBreakthrough
from strategies.cci_strong_breakthrough.strategy import CciStrongBreakthroughConfig
from strategies.cci_strong_breakthrough.strategy import cci
from strategies.cci_strong_breakthrough.strategy import entry_signal
from strategies.cci_strong_breakthrough.strategy import exit_signal


class CciStrongBreakthroughTests(unittest.TestCase):
    def test_cci_matches_pine_mean_deviation_formula(self) -> None:
        self.assertAlmostEqual(cci((1.0, 2.0, 3.0)), 100.0)
        self.assertEqual(cci((2.0, 2.0, 2.0)), 0.0)

    def test_entry_requires_low_cci_recovery_and_strong_close(self) -> None:
        self.assertTrue(entry_signal(-160.0, -155.0, -150.0, 100.0, 100.26, 0.25))
        self.assertFalse(entry_signal(-160.0, -165.0, -150.0, 100.0, 100.26, 0.25))
        self.assertFalse(entry_signal(-149.0, -140.0, -150.0, 100.0, 100.26, 0.25))
        self.assertFalse(entry_signal(-160.0, -155.0, -150.0, 100.0, 100.25, 0.25))

    def test_exit_uses_strict_source_thresholds(self) -> None:
        self.assertTrue(exit_signal(150.01, 150.0, 100.0, 100.0, 8.0))
        self.assertFalse(exit_signal(150.0, 150.0, 100.0, 100.0, 8.0))
        self.assertTrue(exit_signal(0.0, 150.0, 91.99, 100.0, 8.0))
        self.assertFalse(exit_signal(0.0, 150.0, 92.0, 100.0, 8.0))

    def test_invalid_source_ranges_are_rejected(self) -> None:
        common = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        }
        with self.assertRaisesRegex(ValueError, "strength_pct"):
            CciStrongBreakthrough(CciStrongBreakthroughConfig(**common, strength_pct=-0.1))
        with self.assertRaisesRegex(ValueError, "lower_band"):
            CciStrongBreakthrough(CciStrongBreakthroughConfig(**common, lower_band=1.0))
        with self.assertRaisesRegex(ValueError, "upper_band"):
            CciStrongBreakthrough(CciStrongBreakthroughConfig(**common, upper_band=-1.0))

    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        """Discovery exports exactly one concrete config and one concrete strategy."""

        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [value for value in exported if issubclass(value, StrategyConfig)]
        strategies = [value for value in exported if issubclass(value, Strategy)]
        self.assertEqual(configs, [CciStrongBreakthroughConfig])
        self.assertEqual(strategies, [CciStrongBreakthrough])

    def test_default_config_and_marketplace_preserve_contract(self) -> None:
        """Static package metadata preserves source defaults and assigned version."""

        package_dir = Path(__file__).resolve().parents[1]
        default = json.loads((package_dir / "configs/default.json").read_text())
        strategy = default["strategy"]
        self.assertEqual(strategy["cci_length"], 20)
        self.assertEqual(strategy["stop_loss_pct"], 8.0)
        self.assertEqual(strategy["strength_pct"], 0.25)
        self.assertEqual(strategy["upper_band"], 150.0)
        self.assertEqual(strategy["lower_band"], -150.0)
        self.assertEqual(strategy["order_quantity"], 1.0)
        self.assertEqual(strategy["warmup_days"], 20)
        self.assertEqual(
            strategy["bar_type"],
            f"{strategy['instrument_id']}-1-DAY-LAST-EXTERNAL",
        )


if __name__ == "__main__":
    unittest.main()
