from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.cci_zero_cross_trading as strategy_package
from strategies.cci_zero_cross_trading.strategy import CciZeroCrossTrading
from strategies.cci_zero_cross_trading.strategy import CciZeroCrossTradingConfig
from strategies.cci_zero_cross_trading.strategy import crossed_above
from strategies.cci_zero_cross_trading.strategy import crossed_below
from strategies.cci_zero_cross_trading.strategy import pine_cci
from strategies.cci_zero_cross_trading.strategy import source_entry_action
from strategies.cci_zero_cross_trading.strategy import stop_is_active


class CciZeroCrossTradingTests(unittest.TestCase):
    def test_cci_matches_pine_mean_deviation_formula(self) -> None:
        self.assertAlmostEqual(pine_cci((1.0, 2.0, 3.0)), 100.0)
        self.assertEqual(pine_cci((2.0, 2.0, 2.0)), 0.0)

    def test_cross_helpers_preserve_strict_pine_boundaries(self) -> None:
        self.assertTrue(crossed_above(-100.0, -99.0, -100.0))
        self.assertFalse(crossed_above(-99.0, 1.0, -100.0))
        self.assertTrue(crossed_below(100.0, 99.0, 100.0))
        self.assertFalse(crossed_below(99.0, -1.0, 100.0))

    def test_source_uses_threshold_crossings_not_named_zero_crossing(self) -> None:
        self.assertEqual(
            source_entry_action(-101.0, -99.0, -100.0, 100.0),
            OrderSide.BUY,
        )
        self.assertEqual(
            source_entry_action(101.0, 99.0, -100.0, 100.0),
            OrderSide.SELL,
        )
        self.assertIsNone(source_entry_action(-1.0, 1.0, -100.0, 100.0))

    def test_source_stop_values_are_entry_triggers(self) -> None:
        self.assertTrue(stop_is_active(OrderSide.BUY, 50000.0, -100.0))
        self.assertFalse(stop_is_active(OrderSide.SELL, 50000.0, 100.0))
        self.assertTrue(stop_is_active(OrderSide.SELL, 50.0, 100.0))

    def test_invalid_threshold_order_is_rejected(self) -> None:
        common = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        }
        with self.assertRaisesRegex(ValueError, "oversold_level"):
            CciZeroCrossTrading(
                CciZeroCrossTradingConfig(
                    **common,
                    oversold_level=100.0,
                    overbought_level=100.0,
                ),
            )

    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        """Discovery exports exactly one concrete config and one strategy."""

        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [value for value in exported if issubclass(value, StrategyConfig)]
        strategies = [value for value in exported if issubclass(value, Strategy)]
        self.assertEqual(configs, [CciZeroCrossTradingConfig])
        self.assertEqual(strategies, [CciZeroCrossTrading])

    def test_default_config_and_marketplace_preserve_contract(self) -> None:
        """Static metadata preserves source defaults; the version is owned by publication."""

        package_dir = Path(__file__).resolve().parents[1]
        default = json.loads((package_dir / "configs/default.json").read_text())
        strategy = default["strategy"]
        self.assertEqual(strategy["cci_length"], 20)
        self.assertEqual(strategy["oversold_level"], -100.0)
        self.assertEqual(strategy["overbought_level"], 100.0)
        self.assertEqual(strategy["order_quantity"], 1.0)
        self.assertEqual(strategy["warmup_days"], 20)
        self.assertEqual(
            strategy["bar_type"],
            f"{strategy['instrument_id']}-1-DAY-LAST-EXTERNAL",
        )


if __name__ == "__main__":
    unittest.main()
